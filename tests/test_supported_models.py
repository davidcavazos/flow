"""Supported-model tests: tiny-random checkpoints, flow against a pure mlx-vlm baseline.

Marked ``models``, out of the fast default run. Each test loads its model once and runs the shared
checks against an accumulated ``errors`` list, so a run reports everything wrong with a model, not
just the first thing. The baseline caches logits and dtypes, never the model, so open files do not
accumulate as the list grows (mlx-vlm memmaps ~130 PLE shards per load; see ``tests/conftest.py``).

Six tests per model, each checking its entry in ``flow/supported_models.json``
(HF ``model_type`` -> capability list):

* ``test_mlx`` / ``test_gguf`` -- load the model once, then ``verify_model``: logits must be
  **bit-identical** to the mlx-vlm baseline (GGUF after a dtype cast, see ``_cast_to_policy``),
  and the streaming plan must detect what config.json says the model has (experts and/or n-gram).
* ``test_mlx_mtp`` / ``test_gguf_mtp`` -- load with MTP on (a separate load: the drafter is built
  at load), then ``verify_mtp``: a drafter exists and flow's MTP output equals pure mlx-vlm's MTP
  output on the same checkpoint (the ``mtp_baseline`` fixture). The guarantee is fidelity to
  mlx-vlm's speculative loop, not on/off equivalence: mlx-vlm's own verify path drifts from plain
  decode at bf16/quantized precision -- an upstream property flow cannot promise and must not
  paper over -- so the baseline is the reference. The MTP load also gets the ``verify_model``
  checks. A checkpoint with no MTP block checks the ``"no-mtp"`` entry instead: no entry at all
  means flow does not support MTP for the model, ``"no-mtp"`` means the model itself has none.
* ``test_mlx_vision`` / ``test_gguf_vision`` -- the vision tower's features on a fixed image must be
  **bit-identical** to the mlx-vlm baseline's (the ``vision_baseline`` fixture), which is what
  carrying the tower means: a GGUF gets its tower from the mmproj file beside it. A checkpoint with
  no vision tower checks the ``"no-vision"`` entry instead.

The supported_models.json rule (``_verdict``): listed and clean -> pass; listed with errors -> fail;
unlisted with errors -> skip, errors surfaced (a correctly unsupported model is informative, not
red); unlisted and clean -> fail (the file is stale, add the entry).

Failures carry diagnostics -- the config diff against the HF config, the per-tensor weight diff,
and the first layer where hidden states diverge -- so a red test says where to look.

Note: expert/ngram *streaming* is not exercised beyond its plan -- the bf16 test files carry no
quantization codec, so the store keeps the experts resident. The GGUF conversions carry the
checkpoint's own dtype, so the GGUF and MLX files hold bit-identical weights and both formats are
comparable against the same baseline.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import mlx.core as mx
from mlx.utils import tree_flatten

import mlx_vlm

from flow.engine import load as flow_load
from flow.inspect import SUPPORTED_MODELS, inspect as flow_inspect
from flow.runtime import mtp
from flow.settings import Settings

# tiny-random checkpoints, named by model type; the tiny-random/ org prefix is added at download
MODELS = ["qwen3.5", "qwen3.5-moe", "qwen4-moe"]
HF_ORG = "tiny-random"

MODELS_DIR = Path(__file__).parent / "models"

# the llama.cpp converter, downloaded once into tests/models: the script and the two flat packages
# it imports (conversion/ and gguf-py/gguf/). master's converter is split across them, and the repo's
# gguf-py is newer than any released gguf, so all three come from the same place.
CONVERTER_DIR = MODELS_DIR / "llama.cpp"
CONVERTER = CONVERTER_DIR / "convert_hf_to_gguf.py"
_LLAMA_CPP_API = "https://api.github.com/repos/ggml-org/llama.cpp/contents/"
_LLAMA_CPP_RAW = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/"


def _converter() -> Path:
    """The converter script, downloaded on first use. Skips the test when it cannot be fetched."""
    if not _converter_present():
        try:
            _download_converter()
        except Exception as e:
            pytest.skip(f"GGUF converter download failed: {type(e).__name__}: {e}")
        if not _converter_present():
            pytest.skip("GGUF converter download incomplete")
    return CONVERTER


def _converter_present() -> bool:
    return (CONVERTER.exists()
            and (CONVERTER_DIR / "conversion" / "__init__.py").exists()
            and (CONVERTER_DIR / "gguf-py" / "gguf" / "__init__.py").exists())


def _download_converter() -> None:
    import urllib.request

    def fetch(url: str, dest: Path) -> None:
        with urllib.request.urlopen(url) as r:
            dest.write_bytes(r.read())

    def listing(repo_path: str) -> list:
        with urllib.request.urlopen(_LLAMA_CPP_API + repo_path) as r:
            return [e["name"] for e in json.load(r)
                    if e["type"] == "file" and e["name"].endswith(".py")]

    CONVERTER_DIR.mkdir(parents=True, exist_ok=True)
    fetch(_LLAMA_CPP_RAW + "convert_hf_to_gguf.py", CONVERTER)
    for repo_path, dest in (("conversion", CONVERTER_DIR / "conversion"),
                            ("gguf-py/gguf", CONVERTER_DIR / "gguf-py" / "gguf")):
        dest.mkdir(parents=True, exist_ok=True)
        for name in listing(repo_path):
            fetch(f"{_LLAMA_CPP_RAW}{repo_path}/{name}", dest / name)


# a fixed prompt prefix, as token ids: short, deterministic, and valid for every vocab here
IDS = [7, 8, 9, 10, 11, 12, 13, 14]
PROMPT = "The quick brown fox"
GEN_TOKENS = 16


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def hf_dir():
    """Download (once) and return the HF checkpoint directory for a repo id."""
    def get(model: str) -> Path:
        from huggingface_hub import snapshot_download
        local = MODELS_DIR / model
        if (local / "config.json").exists():
            return local
        local.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=f"{HF_ORG}/{model}", local_dir=str(local))
        return local
    return get


# the checkpoint's stored dtype -> the llama.cpp converter's --outtype
_DTYPE_TO_OUTTYPE = {"bfloat16": "bf16", "float16": "f16", "float32": "f32"}


def _checkpoint_outtype(src) -> str:
    """The GGUF outtype matching the checkpoint's own dtype (root or text config)."""
    cfg = json.loads((Path(src) / "config.json").read_text())
    for section in (cfg, cfg.get("text_config") or {}):
        dtype = section.get("dtype") or section.get("torch_dtype")
        if dtype:
            return _DTYPE_TO_OUTTYPE.get(str(dtype).removeprefix("torch."), "f32")
    return "f32"


@pytest.fixture(scope="module")
def gguf(hf_dir):
    """Convert (once) to GGUF in the checkpoint's own dtype + mmproj, return (main, mmproj) paths.
    The dtype matches the checkpoint so the GGUF and MLX files carry bit-identical weights -- the
    MTP baseline comparison is only exact between same-dtype models."""
    def get(model: str):
        src = hf_dir(model)
        outtype = _checkpoint_outtype(src)
        main = MODELS_DIR / f"{model}-{outtype}.gguf"
        mmproj = MODELS_DIR / f"mmproj-{model}-{outtype}.gguf"
        if main.exists() and mmproj.exists():
            return main, mmproj
        if _no_torch():
            pytest.skip("torch is unavailable, so the GGUF converter cannot run (install torch)")
        converter = _converter()
        for out, extra in ((main, []), (mmproj, ["--mmproj"])):
            cmd = [sys.executable, str(converter), str(src), "--outtype", outtype,
                   "--outfile", str(out), *extra]
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=CONVERTER_DIR)
            if r.returncode != 0:
                pytest.skip(f"conversion to {out.name} failed: {r.stderr.strip()[-400:]}")
        return main, mmproj
    return get


@pytest.fixture(scope="module")
def baseline(hf_dir):
    """Pure mlx-vlm baseline: the logits and the dtype policy are computed once and cached; the
    model itself is not kept. A PLE model memmaps ~130 shards -- each an open file -- so caching
    the model would exhaust the fd limit as the model list grows. ``get`` returns
    ``(logits, dtype_policy, load_model)``; ``load_model()`` reloads on demand, and only
    ``_diagnose`` (the failure path) needs the model."""
    computed = {}

    def get(model: str):
        if model not in computed:
            net, _proc = mlx_vlm.utils.load(str(hf_dir(model)))
            net.eval()
            logits = _logits(net, IDS)
            policy = {k: v.dtype for k, v in tree_flatten(net.parameters())}
            # the model goes out of scope here: its memmapped shards are released
            computed[model] = (logits, policy,
                               lambda model=model: _load_baseline(hf_dir, model))
        return computed[model]
    return get


def _load_baseline(hf_dir, model):
    """A fresh pure mlx-vlm baseline model -- the failure path's diagnose needs it."""
    net, _proc = mlx_vlm.utils.load(str(hf_dir(model)))
    net.eval()
    return net


def _mtp_baseline_text(hf_dir, model: str) -> str:
    """Pure mlx-vlm's MTP-on generation for a model: the reference flow's MTP path must
    reproduce. The target is mlx-vlm's own load and the drafter is mlx-vlm's own splitter; the
    one thing shared with flow is the architecture alias (``mtp.MODEL_TYPE_ALIASES``), because
    mlx-vlm cannot resolve qwen4_moe's MTP head under its wrapper name at all -- its drafter's
    compatibility check wants the alias the target declares. The generation settings mirror flow's
    plan (``generate_args``: KV quantization and the rest) so the comparison isolates flow's
    pipeline from the run configuration; the test controls length and temperature."""
    from mlx_vlm.generate import stream_generate

    from flow.plan import generate_args

    src = hf_dir(model)
    spec = flow_inspect(str(src))
    splitter = mtp.splitter_for(spec)
    if splitter is None:
        raise RuntimeError(f"{model}: no MTP splitter to build the baseline drafter")
    net, proc = mlx_vlm.utils.load(str(src))
    net.eval()
    alias = next(iter(mtp.MODEL_TYPE_ALIASES.get(spec.model_type, ())), None)
    if alias is not None:
        # flow retypes the config at build time (runtime.mtp.target_config); the baseline applies
        # the same retype to the loaded model so the drafter's compatibility check passes
        getattr(net, "language_model", net).args.model_type = alias
    drafter = splitter.load(src, source_config=spec.config)
    drafts = int(Settings().mtp_drafts or 0)
    block = {} if drafts <= 0 else {"draft_block_size": drafts + 1}
    args = {k: v for k, v in generate_args(spec, Settings()).items()
            if k not in ("max_tokens", "temperature")}
    return "".join(c.text for c in stream_generate(
        net, proc, PROMPT, draft_model=drafter, draft_kind=mtp.kind_for(spec),
        max_tokens=GEN_TOKENS, temperature=0, verbose=False, **block, **args))


@pytest.fixture(scope="module")
def mtp_baseline(hf_dir):
    """Pure mlx-vlm's MTP output per model, computed once and cached (see ``_mtp_baseline_text``)."""
    computed = {}

    def get(model: str) -> str:
        if model not in computed:
            computed[model] = _mtp_baseline_text(hf_dir, model)
        return computed[model]
    return get


@pytest.fixture(scope="module")
def vision_baseline(hf_dir):
    """The mlx-vlm baseline's vision-tower features for a fixed image, computed once and cached
    (see ``_compute_vision_baseline``). ``get`` returns ``(inputs, features, dtype_policy)``."""
    computed = {}

    def get(model: str):
        if model not in computed:
            computed[model] = _compute_vision_baseline(hf_dir, model)
        return computed[model]
    return get


# --------------------------------------------------------------------------- helpers

def _no_torch():
    try:
        import torch  # noqa: F401
        return False
    except ImportError:
        return True


def _logits(model, ids):
    out = model(mx.array([ids]))
    return np.array(out.logits.astype(mx.float32), dtype=np.float64)


def _compute_vision_baseline(hf_dir, model: str):
    """Load the baseline once, build the vision inputs with its processor from a fixed random image,
    and return ``(inputs, features, dtype_policy)``. The model is not kept."""
    from PIL import Image
    from mlx_vlm.utils import prepare_inputs

    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    net, proc = mlx_vlm.utils.load(str(hf_dir(model)))
    net.eval()
    prompt = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = prepare_inputs(proc, prompts=prompt, images=[image])
    features = _vision_features(net, inputs)
    policy = {k: v.dtype for k, v in tree_flatten(net.parameters())}
    return inputs, features, policy


def _vision_features(model, inputs):
    """The vision tower's hidden states for the prepared image inputs."""
    out, _ = model.vision_tower(inputs["pixel_values"], inputs["image_grid_thw"])
    return np.array(out.astype(mx.float32), dtype=np.float64)


def _set_param(root, path, value):
    parts = path.split(".")
    mod = root
    for p in parts[:-1]:
        mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
    setattr(mod, parts[-1], value)


def _cast_to_policy(flow_model, policy):
    """Cast flow's weights to the baseline's dtype, by name, so the comparison isolates flow's
    pipeline from the GGUF-vs-HF precision difference. A no-op on the MLX path, whose dtypes
    already match. ``policy`` is the baseline's ``{name: dtype}`` -- the dtypes alone, so the
    baseline model need not be held."""
    for k, v in tree_flatten(flow_model.parameters()):
        if k in policy and v.dtype != policy[k]:
            _set_param(flow_model, k, v.astype(policy[k]))


def _text_config(cfg: dict) -> dict:
    return cfg.get("text_config", cfg) or {}


def _config_diff(spec, hf_dir) -> str:
    """flow's built config vs the HF config.json: keys where flow states a different value, plus a
    count of the HF keys flow leaves unset (mlx-vlm fills those from its dataclass defaults)."""
    hf = _text_config(json.loads((Path(hf_dir) / "config.json").read_text()))
    got = _text_config(spec.config)
    disagree, unset = [], 0
    for k in sorted(set(hf) | set(got)):
        a, b = got.get(k), hf.get(k)
        if isinstance(a, (list, dict)) or isinstance(b, (list, dict)):
            continue
        if a is None:
            if b is not None:
                unset += 1
        elif a != b:
            disagree.append(f"    {k}: flow={a!r} hf={b!r}")
    lines = [f"config: {len(disagree)} disagreements, {unset} HF keys flow leaves unset"]
    lines += disagree
    return "\n".join(lines)


def _weight_diff(base_model, flow_model, limit=8) -> str:
    """Per-tensor weight differences over the whole model, dtype-aware, worst first -- plus name
    coverage. The vision tower is included: a GGUF carries it in the mmproj file beside the model."""
    base = dict(tree_flatten(base_model.parameters()))
    flow = dict(tree_flatten(flow_model.parameters()))
    missing = [k for k in base if k not in flow]
    diffs = []
    for k, v in base.items():
        if k not in flow:
            continue
        a = np.array(flow[k].astype(mx.float32))
        b = np.array(v.astype(mx.float32))
        if a.shape != b.shape:
            diffs.append((k, float("inf"), f"shape {a.shape} vs {b.shape}"))
            continue
        d = float(np.abs(a - b).max())
        if d > 0:
            diffs.append((k, d, ""))
    diffs.sort(key=lambda x: -x[1])
    lines = [f"weight diff: {len(diffs)} tensors differ, {len(missing)} missing "
             f"(of {len(base)} baseline)"]
    for k, d, note in diffs[:limit]:
        lines.append(f"    {k}: maxdiff={d:.3e} {note}".rstrip())
    if missing:
        lines.append("    missing: " + ", ".join(missing[:4]))
    return "\n".join(lines)


def _layer_bisect(base_model, flow_model, ids) -> str:
    """The first layer where hidden states diverge, via mlx-vlm's hidden_sink."""
    try:
        def capture(wrapper):
            lm = wrapper.language_model
            x = mx.array([ids])
            position_ids, _ = lm.get_rope_index(x)
            embeds = lm.model.embed_tokens(x)
            sink = []
            n = len(lm.model.layers)
            lm.model(x, inputs_embeds=embeds, position_ids=position_ids,
                     capture_layer_ids=list(range(n)), hidden_sink=sink)
            return [np.array(h.astype(mx.float32), dtype=np.float64).ravel() for h in sink]

        a = capture(base_model)
        b = capture(flow_model)
        for i, (x, y) in enumerate(zip(a, b)):
            if x.shape != y.shape:
                return f"hidden states diverge at layer {i} (shape {x.shape} vs {y.shape})"
            d = float(np.abs(x - y).max())
            if d > 0:
                return f"hidden states first diverge at layer {i} (maxdiff {d:.3e})"
        return "hidden states identical through every layer"
    except Exception as e:  # architecture without hidden_sink support
        return f"layer bisect unavailable: {type(e).__name__}: {e}"


def _diagnose(spec, hf_dir, base_model, flow_model) -> str:
    return "\n".join([
        _config_diff(spec, hf_dir),
        _weight_diff(base_model, flow_model),
        _layer_bisect(base_model, flow_model, IDS),
    ])


def _config_streams(cfg: dict) -> set:
    """What config.json says the model has: experts iff ``num_experts`` > 1, an n-gram table iff
    it declares PLE. Derived from the config, not an arch dictionary, so supporting a new
    architecture needs no change here."""
    t = _text_config(cfg)
    want = set()
    if (t.get("num_experts") or 0) > 1:
        want.add("expert")
    if "ple_layer_ids" in t or "ple_layer_ids" in cfg:
        want.add("ngram")
    return want


def _listed(spec, fmt: str) -> bool:
    return fmt in SUPPORTED_MODELS.get(spec.model_type, [])


def _verdict(spec, fmt: str, errors: list):
    """Apply the supported_models.json rule to the accumulated errors: pass when clean and listed,
    fail on a listed model's errors or a stale file, skip a correctly unsupported model."""
    if _listed(spec, fmt):
        if errors:
            pytest.fail(f"{spec.model_type}/{fmt} is listed as supported but failed:\n"
                        + "\n".join(errors))
        return
    if errors:
        pytest.skip(f"{spec.model_type}/{fmt} is not supported and does not load:\n"
                    + "\n".join(errors))
    pytest.fail(f"{spec.model_type}/{fmt} passes but is missing from supported_models.json "
                "-- add the entry")


# --------------------------------------------------------------------------- shared checks

def verify_model(spec, fmt, model, baseline, src, errors):
    """The main-path checks on a loaded flow model: (a) logits bit-identical to the mlx-vlm
    baseline, (b) the streaming plan detects what config.json says the model has. Appends to
    ``errors``, never raises. ``baseline`` is the fixture's ``(logits, policy, load_model)``;
    ``src`` is the HF checkpoint directory, for the failure diagnostics."""
    base_logits, policy, load_model = baseline
    _cast_to_policy(model, policy)
    got = _logits(model, IDS)
    if not np.array_equal(base_logits, got):
        errors.append(f"{spec.model_type}/{fmt}: logits differ from the mlx-vlm baseline\n"
                      + _diagnose(spec, src, load_model(), model))

    want = _config_streams(json.loads((Path(src) / "config.json").read_text()))
    plan = spec.plan_streams()
    got_kinds = {k for k in plan.values()}
    if got_kinds != want:
        missing, extra = sorted(want - got_kinds), sorted(got_kinds - want)
        errors.append(f"{spec.model_type}/{fmt}: config says the model has {sorted(want)}, the "
                      f"streaming plan detected {sorted(got_kinds)}"
                      + (f" -- missing {missing}" if missing else "")
                      + (f" -- unexpected {extra}" if extra else "")
                      + "; check flow.runtime.partition's EXPERT_RE/NGRAM_RE against the file's "
                        "tensor names")
    # stream_kinds is the plan through the codec gate: never more than the plan, and the whole
    # plan when the checkpoint is quantized
    kinds = set(spec.stream_kinds)
    if not kinds <= set(plan):
        errors.append(f"{spec.model_type}/{fmt}: stream_kinds {sorted(kinds)} exceeds the plan "
                      f"{sorted(got_kinds)}")
    if spec.quantized() and kinds != set(plan):
        errors.append(f"{spec.model_type}/{fmt}: quantized, but stream_kinds {sorted(kinds)} "
                      f"is not the full plan {sorted(got_kinds)}")


def verify_mtp(spec, model, baseline_text, errors):
    """The MTP checks on a model loaded with ``mtp=on``: a drafter was built, and flow's MTP
    output equals pure mlx-vlm's MTP output on the same checkpoint. Not on/off equivalence:
    mlx-vlm's own verify loop drifts from plain decode at bf16/quantized precision (upstream),
    so reproducing its baseline is the guarantee flow can make. Appends to ``errors``."""
    if model.drafter is None:
        errors.append(f"{spec.model_type}: mtp=on built no drafter")
        return
    on, _ = model.generate(PROMPT, max_tokens=GEN_TOKENS, temperature=0)
    if on != baseline_text:
        errors.append(f"{spec.model_type}: mtp output differs from the mlx-vlm baseline:\n"
                      f"  baseline: {baseline_text!r}\n  flow:     {on!r}")


def verify_vision(spec, fmt, model, baseline, errors):
    """The vision check on a loaded flow model: the vision tower's features on a fixed image must be
    **bit-identical** to the mlx-vlm baseline's (after the dtype cast). This is what carrying the
    tower means -- its weights and forward are the baseline's. Appends to ``errors``."""
    inputs, base_features, policy = baseline
    _cast_to_policy(model, policy)
    got = _vision_features(model, inputs)
    if not np.array_equal(base_features, got):
        diff = float(np.abs(base_features - got).max()) if base_features.shape == got.shape \
            else float("inf")
        errors.append(f"{spec.model_type}/{fmt}: vision features differ from the mlx-vlm baseline "
                      f"(maxdiff {diff:.3e}, shape {got.shape} vs {base_features.shape})")


def _mtp_load(spec, fmt, errors):
    """Load with MTP on, or record why it cannot load. Returns None when the load is impossible;
    a file with no MTP block is not an error here -- the verdict decides what it means."""
    if spec.gaps:
        errors.append(f"inspect gaps: {'; '.join(spec.gaps)}")
        return None
    if not spec.mtp.get("names"):
        return None
    if mtp.splitter_for(spec) is None:
        errors.append(f"{fmt}: mlx-vlm has no MTP splitter for {spec.model_type!r}")
        return None
    try:
        return flow_load(spec, Settings(mtp="on"))
    except Exception as e:
        errors.append(f"{fmt}: mtp=on load failed: {type(e).__name__}: {e}")
        return None


# --------------------------------------------------------------------------- tests

@pytest.mark.models
@pytest.mark.parametrize("model", MODELS)
def test_mlx(model, hf_dir, baseline):
    """flow's MLX path: one load, then logits vs the baseline and stream detection."""
    errors = []
    src = hf_dir(model)
    spec = flow_inspect(str(src))
    if not spec.gaps:
        m = flow_load(spec)
        m.model.eval()
        verify_model(spec, "mlx", m.model, baseline(model), src, errors)
    _verdict(spec, "mlx", errors)


@pytest.mark.models
@pytest.mark.parametrize("model", MODELS)
def test_gguf(model, hf_dir, gguf, baseline):
    """flow's GGUF path: one load, then logits vs the baseline and stream detection."""
    errors = []
    src = hf_dir(model)
    main, _mmproj = gguf(model)
    spec = flow_inspect(str(main))
    if not spec.gaps:
        m = flow_load(spec)
        m.model.eval()
        verify_model(spec, "gguf", m.model, baseline(model), src, errors)
    _verdict(spec, "gguf", errors)


@pytest.mark.models
@pytest.mark.parametrize("model", MODELS)
def test_mlx_mtp(model, hf_dir, baseline, mtp_baseline):
    """flow's MLX path with MTP: a separate MTP load, the baseline comparison, and the
    verify_model checks on it. A file with no MTP block checks the ``no-mtp`` entry."""
    errors = []
    src = hf_dir(model)
    spec = flow_inspect(str(src))
    fmt = "mlx.mtp" if spec.mtp.get("names") else "no-mtp"
    m = _mtp_load(spec, fmt, errors)
    if m is not None:
        base = baseline(model)
        # normalize the file's precision to the baseline's before any comparison: the GGUF file
        # stores norms f32 (a converter artifact) and both the generation and the logits checks are
        # against the bf16 mlx-vlm model. verify_model casts again -- a no-op here.
        _cast_to_policy(m.model, base[1])
        verify_mtp(spec, m, mtp_baseline(model), errors)
        verify_model(spec, fmt, m.model, base, src, errors)
    _verdict(spec, fmt, errors)


@pytest.mark.models
@pytest.mark.parametrize("model", MODELS)
def test_gguf_mtp(model, hf_dir, gguf, baseline, mtp_baseline):
    """flow's GGUF path with MTP: a separate MTP load, the baseline comparison, and the
    verify_model checks on it. A file with no MTP block checks the ``no-mtp`` entry."""
    errors = []
    src = hf_dir(model)
    main, _mmproj = gguf(model)
    spec = flow_inspect(str(main))
    fmt = "gguf.mtp" if spec.mtp.get("names") else "no-mtp"
    m = _mtp_load(spec, fmt, errors)
    if m is not None:
        base = baseline(model)
        # normalize the file's precision to the baseline's before any comparison: the GGUF file
        # stores norms f32 (a converter artifact) and both the generation and the logits checks are
        # against the bf16 mlx-vlm model. verify_model casts again -- a no-op here.
        _cast_to_policy(m.model, base[1])
        verify_mtp(spec, m, mtp_baseline(model), errors)
        verify_model(spec, fmt, m.model, base, src, errors)
    _verdict(spec, fmt, errors)


@pytest.mark.models
@pytest.mark.parametrize("model", MODELS)
def test_mlx_vision(model, hf_dir, vision_baseline):
    """flow's MLX path with vision: the vision tower's features must be bit-identical to the
    baseline's on a fixed image. A file with no vision tower checks the ``no-vision`` entry."""
    errors = []
    src = hf_dir(model)
    spec = flow_inspect(str(src))
    fmt = "mlx.vision" if spec.vision.get("names") else "no-vision"
    if spec.gaps:
        errors.append(f"inspect gaps: {'; '.join(spec.gaps)}")
    elif spec.vision.get("names"):
        m = flow_load(spec)
        m.model.eval()
        verify_vision(spec, fmt, m.model, vision_baseline(model), errors)
    _verdict(spec, fmt, errors)


@pytest.mark.models
@pytest.mark.parametrize("model", MODELS)
def test_gguf_vision(model, hf_dir, gguf, vision_baseline):
    """flow's GGUF path with vision: the vision tower -- loaded from the mmproj file beside the
    model -- must produce features bit-identical to the baseline's. A file with no vision tower
    checks the ``no-vision`` entry."""
    errors = []
    src = hf_dir(model)
    main, _mmproj = gguf(model)
    spec = flow_inspect(str(main))
    fmt = "gguf.vision" if spec.vision.get("names") else "no-vision"
    if spec.gaps:
        errors.append(f"inspect gaps: {'; '.join(spec.gaps)}")
    elif spec.vision.get("names"):
        m = flow_load(spec)
        m.model.eval()
        verify_vision(spec, fmt, m.model, vision_baseline(model), errors)
    _verdict(spec, fmt, errors)
