"""Supported-model tests: tiny-random checkpoints, flow against a pure mlx-vlm baseline.

For each model in ``MODELS``:

* the HF checkpoint is downloaded to ``tests/models/<name>/`` (cached, gitignored),
* it is converted to unquantized f32 GGUF -- vision included as a separate ``mmproj-`` file, for
  when flow supports vision -- and the MTP block rides along in the main file (cached),
* a pure mlx-vlm baseline is loaded and its logits computed once.

Then, per model, flow is checked against that baseline:

* ``flow-MLX`` must be **bit-identical** (it loads the checkpoint the way mlx-vlm does),
* ``flow-GGUF`` must be **bit-identical** after its weights are cast to the baseline's dtype --
  the GGUF stores zero-centred norms at f32 where mlx-vlm rounds ``(1+w)`` to bf16, and the cast
  equalizes precision so the only thing left to compare is flow's own pipeline. A real bug (a wrong
  name map, a mis-sliced expert, a bad config) shows up as a large logit difference, not rounding.

A model with MTP also gets a generation test: the MTP drafter is speculative, so ``mtp on`` and
``mtp off`` must produce the same tokens.

The pass/fail rule follows ``flow/supported_models.json`` (HF ``model_type`` -> formats):

* listed and matching -> pass; listed and mismatching -> fail (the claim is wrong),
* unlisted and matching -> fail (it should be added); unlisted and mismatching -> skip, with the
  reason surfaced so a known-unsupported arch is informative rather than silent.

Failures and skips carry diagnostics -- the config diff against the HF config, the per-tensor weight
diff, and the first layer where hidden states diverge -- so a red test says where to look.

Note: expert/ngram *streaming* is not exercised here. The f32 test files carry no quantization
codec, and flow only streams codec tensors, so the experts stay resident; the byte-range store path
needs a quantized checkpoint, which cannot be compared bit-for-bit.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import mlx.core as mx
from mlx.utils import tree_flatten

import mlx_vlm

from flow.engine import load as flow_load
from flow.inspect import SUPPORTED_MODELS, inspect as flow_inspect, supported_key
from flow.settings import Settings

MODELS = ["tiny-random/qwen3.5", "tiny-random/qwen3.5-moe", "tiny-random/qwen4-moe"]

MODELS_DIR = Path(__file__).parent / "models"
CONVERTER = Path(os.environ.get("FLOW_HF_TO_GGUF",
                                Path.home() / "src/llama.cpp/convert_hf_to_gguf.py"))

# a fixed prompt prefix, as token ids: short, deterministic, and valid for every vocab here
IDS = [7, 8, 9, 10, 11, 12, 13, 14]
PROMPT = "The quick brown fox"
GEN_TOKENS = 16


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def hf_dir():
    """Download (once) and return the HF checkpoint directory for a repo id."""
    def get(repo_id: str) -> Path:
        from huggingface_hub import snapshot_download
        name = repo_id.split("/")[-1]
        local = MODELS_DIR / name
        if (local / "config.json").exists():
            return local
        local.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=repo_id, local_dir=str(local))
        return local
    return get


@pytest.fixture(scope="module")
def gguf(hf_dir):
    """Convert (once) to f32 GGUF + mmproj, return (main, mmproj) paths."""
    def get(repo_id: str):
        src = hf_dir(repo_id)
        name = repo_id.split("/")[-1]
        main = MODELS_DIR / f"{name}-f32.gguf"
        mmproj = MODELS_DIR / f"mmproj-{name}-f32.gguf"
        if main.exists() and mmproj.exists():
            return main, mmproj
        if not CONVERTER.exists():
            pytest.skip(f"GGUF converter not found at {CONVERTER} "
                        "(set FLOW_HF_TO_GGUF to your convert_hf_to_gguf.py)")
        if _no_torch():
            pytest.skip("torch is unavailable, so the GGUF converter cannot run "
                        "(install torch, or set FLOW_HF_TO_GGUF to a python with it)")
        for out, extra in ((main, []), (mmproj, ["--mmproj"])):
            cmd = [sys.executable, str(CONVERTER), str(src), "--outtype", "f32",
                   "--outfile", str(out), *extra]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                pytest.skip(f"conversion to {out.name} failed: {r.stderr.strip()[-400:]}")
        return main, mmproj
    return get


@pytest.fixture(scope="module")
def baseline(hf_dir):
    """Load the checkpoint with pure mlx-vlm (once) and return (model, logits)."""
    computed = {}

    def get(repo_id: str):
        if repo_id not in computed:
            model, _proc = mlx_vlm.utils.load(str(hf_dir(repo_id)))
            model.eval()
            computed[repo_id] = (model, _logits(model, IDS))
        return computed[repo_id]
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


def _set_param(root, path, value):
    parts = path.split(".")
    mod = root
    for p in parts[:-1]:
        mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
    setattr(mod, parts[-1], value)


def _cast_to_policy(flow_model, base_model):
    """Cast flow's weights to the baseline's dtype, by name, so the comparison isolates flow's
    pipeline from the GGUF-vs-HF precision difference."""
    base = dict(tree_flatten(base_model.parameters()))
    for k, v in tree_flatten(flow_model.parameters()):
        if k in base and v.dtype != base[k].dtype:
            _set_param(flow_model, k, v.astype(base[k].dtype))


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
    """Per-tensor weight differences over the text model, dtype-aware, worst first -- plus name
    coverage. The vision tower is skipped: a GGUF carries no vision weights, so flow's are
    placeholders, and the text logits never touch them."""
    base = {k: v for k, v in tree_flatten(base_model.parameters())
            if "vision_tower" not in k}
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


def _listed(spec, fmt: str) -> bool:
    return fmt in SUPPORTED_MODELS.get(supported_key(spec), [])


def _check(fmt, spec, base_model, base_logits, got_logits, hf_dir, flow_model):
    """Apply the supported_models.json rule; raise/skip with diagnostics on the informative cases."""
    match = np.array_equal(base_logits, got_logits)
    listed = _listed(spec, fmt)
    if listed and match:
        return
    report = _diagnose(spec, hf_dir, base_model, flow_model)
    key = supported_key(spec)
    if listed and not match:
        pytest.fail(f"{key}/{fmt} is listed as supported but does not match.\n{report}")
    if not listed and match:
        pytest.fail(f"{key}/{fmt} matches the baseline but is not in "
                    f"supported_models.json -- add it.\n{report}")
    # unlisted and mismatching: correctly unsupported; surface why, don't fail
    pytest.skip(f"{key}/{fmt} is not supported.\n{report}")


# --------------------------------------------------------------------------- tests

@pytest.mark.parametrize("repo_id", MODELS)
def test_flow_mlx(repo_id, hf_dir, baseline):
    """flow's MLX path must reproduce the mlx-vlm baseline bit-for-bit."""
    src = hf_dir(repo_id)
    base_model, base_logits = baseline(repo_id)
    spec = flow_inspect(str(src))
    if spec.gaps:
        _unsupported_skip(spec, "mlx", f"inspect gaps: {'; '.join(spec.gaps)}")
    model = flow_load(spec)
    model.model.eval()
    _check("mlx", spec, base_model, base_logits, _logits(model.model, IDS), src, model.model)


@pytest.mark.parametrize("repo_id", MODELS)
def test_flow_gguf(repo_id, hf_dir, gguf, baseline):
    """flow's GGUF path must reproduce the baseline bit-for-bit (after dtype alignment)."""
    src = hf_dir(repo_id)
    main, _mmproj = gguf(repo_id)
    base_model, base_logits = baseline(repo_id)
    spec = flow_inspect(str(main))
    if spec.gaps:
        _unsupported_skip(spec, "gguf", f"inspect gaps: {'; '.join(spec.gaps)}")
    model = flow_load(spec)
    model.model.eval()
    _cast_to_policy(model.model, base_model)
    _check("gguf", spec, base_model, base_logits, _logits(model.model, IDS), src, model.model)


@pytest.mark.parametrize("repo_id", MODELS)
def test_mtp_generation(repo_id, hf_dir, gguf):
    """The MTP drafter is speculative: mtp on and off must emit the same tokens."""
    src = hf_dir(repo_id)
    main, _mmproj = gguf(repo_id)
    spec = flow_inspect(str(main))
    if spec.gaps or not spec.mtp.get("names"):
        pytest.skip(f"{repo_id}: no MTP block or inspect gaps")

    def run(mtp):
        model = flow_load(spec, Settings(mtp=mtp))
        model.model.eval()
        if mtp == "on":
            assert model.drafter is not None, "mtp=on built no drafter"
        answer, _metrics = model.generate(PROMPT, max_tokens=GEN_TOKENS, temperature=0)
        return answer

    off, on = run("off"), run("on")
    assert on == off, f"mtp on/off diverge:\n  off: {off!r}\n  on:  {on!r}"


def _unsupported_skip(spec, fmt, why):
    if _listed(spec, fmt):
        pytest.fail(f"{supported_key(spec)}/{fmt} is listed as supported but cannot load: {why}")
    pytest.skip(f"{supported_key(spec)}/{fmt} is not supported: {why}")