"""Generate tiny random checkpoints from transformers, so the supported-model tests need no
downloaded checkpoint and no per-architecture name mapping.

transformers' runtime ``state_dict`` already carries the HF weight names (``experts.gate_up_proj``,
``shard_N``, ``model.language_model.*``), so a generated checkpoint is converter-ready with no
tree->HF rewriting.

Every arch states its family's HF ``repo`` -- required, because the real config.json is the source
of truth for structure (rope, softcapping, expert layout); a synthesized one hides gaps the real
checkpoint has. Precedence: generic transformers defaults, then the real config's values over
them, then the arch's ``structure`` overlay; the width keys shrink off the real config. An arch
with no fetchable repo opts out with ``"repo": "skip: <reason>"`` (warned once on stderr) and
falls back to a synthetic tokenizer. A real repo also brings the real tokenizer assets -- qwen4's
GGUF pre-tokenizer hash detection rejects a synthetic one, and the converter rejects a tokenizer
wider than the config's vocab_size.

What stays per architecture (``ARCHES``) is only what transformers cannot derive: the model class,
the converter's ``architectures`` name, the tiny model's structural shape (expert count, layer
types, PLE layer), the MTP attach (transformers has no MTP for these), and the PLE shard expansion.
"""

import json
import shutil
import sys
import urllib.request
from copy import deepcopy
from pathlib import Path

import mlx.nn as nn
import mlx_vlm
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
                          set_seed)

# width-like config keys a tiny model shrinks; structure keys (expert count, layer types, PLE) are
# set per arch below, after this, so they win
WIDTHS = ("hidden_size", "intermediate_size", "moe_intermediate_size",
          "shared_expert_intermediate_size", "head_dim", "vocab_size", "max_position_embeddings",
          "linear_key_head_dim", "linear_value_head_dim", "ple_embed_dim", "ngram_vocab_size_base")

# the shrunk width. 32, not smaller: mlx quantizes in groups of 32/64/128 and a layer's input dim
# must be divisible by the group size, so a width below 32 leaves the hidden projections and the
# embedding unquantizable -- the q4 variant would barely be quantized at all
BASE_WIDTH = 32

# the synthetic tokenizer's vocab: three specials + unk at the low ids the config names, then the
# 256 byte-fallback tokens that let it encode arbitrary text. The config states this as vocab_size
_SYNTH_VOCAB = 4 + 256

# config-backed buffers: integer tensors the config states, not weights -- left at the tree's
# values, never randomized
BACKED = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")

# each architecture's real config.json, cached so the (tiny) download happens once
CONFIG_CACHE = Path(__file__).parent / "models" / "_configs"
# each architecture's tokenizer assets, cached the same way
TOKENIZER_CACHE = Path(__file__).parent / "models" / "_tokenizers"
# the llama.cpp converter, downloaded on first use
CONVERTER_DIR = Path(__file__).parent / "models" / "llama.cpp"
_LLAMA_CPP_API = "https://api.github.com/repos/ggml-org/llama.cpp/contents/"
_LLAMA_CPP_RAW = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/"


def _converter_present() -> bool:
    return ((CONVERTER_DIR / "convert_hf_to_gguf.py").exists()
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
    fetch(_LLAMA_CPP_RAW + "convert_hf_to_gguf.py", CONVERTER_DIR / "convert_hf_to_gguf.py")
    for repo_path, dest in (("conversion", CONVERTER_DIR / "conversion"),
                            ("gguf-py/gguf", CONVERTER_DIR / "gguf-py" / "gguf")):
        dest.mkdir(parents=True, exist_ok=True)
        for name in listing(repo_path):
            fetch(f"{_LLAMA_CPP_RAW}{repo_path}/{name}", dest / name)


def converter() -> Path:
    """The llama.cpp converter script and the two flat packages it imports, downloaded on first
    use. master's converter is split across them, and the repo's gguf-py is newer than any released
    gguf, so all three come from the same place. Raises when the download is incomplete."""
    if not _converter_present():
        _download_converter()
    if not _converter_present():
        raise RuntimeError("GGUF converter download incomplete")
    return CONVERTER_DIR / "convert_hf_to_gguf.py"


def _provenance_path(arch: str) -> Path:
    return CONFIG_CACHE / f"{arch}.provenance.json"


def _read_provenance(arch: str) -> dict:
    try:
        return json.loads(_provenance_path(arch).read_text())
    except (OSError, ValueError):
        return {}


def _write_provenance(arch: str, **fields) -> None:
    prov = _read_provenance(arch)
    prov.update(fields)
    _provenance_path(arch).parent.mkdir(parents=True, exist_ok=True)
    _provenance_path(arch).write_text(json.dumps(prov, indent=2))


_META = {}


def _repo_meta(repo: str):
    """The repo's current file hashes and timestamp -- metadata only, no file contents. The cheap
    way to ask "has this repo changed since we cached it" without re-downloading anything. Memoized:
    the config and the tokenizer both ask, and the suite asks per checkpoint."""
    if repo not in _META:
        _META[repo] = _compute_meta(repo)
    return _META[repo]


def _compute_meta(repo: str):
    from huggingface_hub import HfApi
    try:
        info = HfApi().model_info(repo, files_metadata=True)
    except Exception:
        return None
    return {"sha": info.sha, "lastModified": str(info.lastModified),
            "blobs": {s.rfilename: s.blob_id for s in info.siblings if s.blob_id}}


def _fetch_config(arch: str, repo: str) -> dict:
    """The architecture's real config.json from its HF repo, cached under tests/models/_configs --
    ~5 KB per model, versus the ~10-20 MB a full checkpoint would be. The cache is kept honest by
    the repo's current config.json hash (metadata, no re-download): a changed hash re-fetches, and
    the hash, commit and timestamp are recorded beside it as provenance."""
    cache = CONFIG_CACHE / f"{arch}.json"
    meta = _repo_meta(repo)
    current = (meta or {}).get("blobs", {}).get("config.json")
    if cache.exists() and (current is None
                           or current == _read_provenance(arch).get("config_blob")):
        return json.loads(cache.read_text())
    url = f"https://huggingface.co/{repo}/raw/main/config.json"
    with urllib.request.urlopen(url, timeout=30) as response:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(response.read())
    if meta:
        _write_provenance(arch, repo=repo, sha=meta["sha"],
                          lastModified=meta["lastModified"], config_blob=current)
    return json.loads(cache.read_text())


_WARNED = set()


def _repo(model_type: str, spec: dict):
    """The arch's real config source -- required: the family's own config.json is the source of
    truth for structure. ``"skip: <reason>"`` opts out and warns, for a family with no fetchable
    repo."""
    repo = spec.get("repo")
    if repo is None:
        raise KeyError(f"{model_type}: 'repo' is required -- build from the family's real "
                       f"config.json, or opt out with \"repo\": \"skip: <reason>\"")
    if repo.startswith("skip:"):
        if model_type not in _WARNED:
            _WARNED.add(model_type)
            print(f"warning: {model_type} skips its real config: {repo[len('skip:'):].strip()}",
                  file=sys.stderr)
        return None
    return repo


def _apply_real(cfg, section, real: dict) -> None:
    """The real config's values win over the generic defaults -- update, replace, add. The wrapper
    keys belong to the generic config and the ARCHES overlay: model_type, architectures, and the
    section/vision nesting, which _apply_vision merges."""
    real_section = real.get("text_config", real)
    for target, source in ((cfg, real), (section, real_section)):
        for key, value in source.items():
            if key in ("model_type", "architectures", "text_config", "vision_config"):
                continue
            setattr(target, key, value)


def _apply_vision(cfg, spec: dict, real: dict) -> None:
    """The real vision tower's structure over the generic one, then the arch's vision spec shrinks
    it. A family whose generic config carries no tower (gemma4) states its own."""
    rv = real.get("vision_config") or {}
    vision = spec.get("vision")
    if not rv and vision is None:
        return
    vc = getattr(cfg, "vision_config", None)
    if vc is None:
        from transformers.models.gemma4 import Gemma4VisionConfig
        vc = Gemma4VisionConfig()
        cfg.vision_config = vc
    for key, value in rv.items():
        setattr(vc, key, value)
    if vision:
        for key, value in vision.items():
            setattr(vc, key, value)


def _vocab_size(arch: str) -> int:
    """The fetched tokenizer's vocab size, rounded up to a multiple of 64 so the embedding stays
    quantizable; the GGUF converter rejects a tokenizer wider than the config's vocab_size."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_CACHE / arch))
    return -(-len(tok.vocab) // 64) * 64


def _fetch_tokenizer(arch: str, repo: str) -> Path:
    """The architecture's tokenizer assets from its HF repo, cached under tests/models/_tokenizers.
    The GGUF converter needs the real tokenizer -- qwen4 hash-detects the pre-tokenizer and rejects
    a synthetic one -- so fetch it alongside the config rather than fake one. snapshot_download
    re-fetches what changed; the tokenizer hashes ride in the provenance for the record."""
    cache = TOKENIZER_CACHE / arch
    if not (cache / "tokenizer_config.json").exists():
        cache.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=repo, local_dir=str(cache),
                          ignore_patterns=["*.safetensors", "*.bin", "*.gguf", "*.h5"])
    meta = _repo_meta(repo)
    if meta:
        _write_provenance(arch, tokenizer_blobs={k: v for k, v in meta["blobs"].items()
                                                 if k.startswith("tokenizer") or k.endswith(".jinja")})
    return cache


_STALE = {}


def stale(model_type: str):
    """Has the arch's repo changed since its config was cached? True or False, or None when unknown
    (no repo, opted out, no provenance yet, or the metadata call failed). Memoized: the suite asks
    per checkpoint, and the answer is a metadata call, not a download."""
    if model_type in _STALE:
        return _STALE[model_type]
    repo = ARCHES.get(model_type, {}).get("repo")
    result = None
    if repo and not str(repo).startswith("skip:"):
        recorded = _read_provenance(model_type).get("config_blob")
        current = (_repo_meta(repo) or {}).get("blobs", {}).get("config.json")
        if recorded and current:
            result = current != recorded
    _STALE[model_type] = result
    return result


def _copy_assets(src: Path, dst: Path) -> None:
    """Copy a checkpoint dir's tokenizer assets into ``dst`` -- everything tinygen did not write
    itself; config.json and model.safetensors are tinygen's, the rest are the fetched assets."""
    for item in sorted(src.iterdir()):
        if item.name in ("config.json", "model.safetensors") \
                or item.name.endswith((".index.json", ".safetensors")) \
                or item.name.startswith("."):
            continue
        if item.is_dir():
            shutil.copytree(item, dst / item.name, dirs_exist_ok=True)
        else:
            shutil.copy(item, dst / item.name)


def _qwen4_mtp(model, config) -> None:
    """Attach the MTP head transformers lacks: two projections, two pre-fusion norms, one QSA
    decoder layer and the shared hyper-connection mixer (the source checkpoint's own structure)."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm
    backbone = model.model.language_model
    tc = backbone.config
    width = tc.hidden_size
    model.mtp = torch.nn.ModuleDict({
        "fc_embedding": torch.nn.Linear(width, width, bias=False, dtype=torch.bfloat16),
        "fc_hidden": torch.nn.Linear(width, width, bias=False, dtype=torch.bfloat16),
        "pre_fc_norm_embedding": Qwen4MoeTextRMSNorm(width, eps=tc.rms_norm_eps).to(torch.bfloat16),
        "pre_fc_norm_hidden": Qwen4MoeTextRMSNorm(width * tc.hc_count, eps=tc.rms_norm_eps).to(torch.bfloat16),
        "layers": torch.nn.ModuleList([deepcopy(backbone.layers[-1])]),
        "hyper_connection_mixer": deepcopy(backbone.hyper_connection_mixer),
    })


def _qwen35_mtp(model, config) -> None:
    """Attach the MTP head transformers lacks: an fc, two pre-fusion norms, a final norm and one
    full-attention decoder layer (the source checkpoint's own structure)."""
    backbone = model.model.language_model
    tc = backbone.config
    width = tc.hidden_size
    norm = type(backbone.layers[-1].input_layernorm)
    model.mtp = torch.nn.ModuleDict({
        "fc": torch.nn.Linear(width * 2, width, bias=False, dtype=torch.bfloat16),
        "pre_fc_norm_embedding": norm(width, eps=tc.rms_norm_eps).to(torch.bfloat16),
        "pre_fc_norm_hidden": norm(width, eps=tc.rms_norm_eps).to(torch.bfloat16),
        "norm": norm(width, eps=tc.rms_norm_eps).to(torch.bfloat16),
        "layers": torch.nn.ModuleList([deepcopy(backbone.layers[-1])]),
    })


# the qwen3.5 pair share their text structure; the moe one adds the expert counts
_QWEN35 = {"num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 4,
           "head_dim": 32, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
           "full_attention_interval": 4, "linear_num_key_heads": 4, "linear_num_value_heads": 8,
           "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
           "attn_output_gate": True, "mtp_num_hidden_layers": 1,
           "mtp_use_dedicated_embeddings": False, "rms_norm_eps": 1e-6,
           "max_position_embeddings": 4096,
           "eos_token_id": 1, "bos_token_id": 0, "pad_token_id": 2}
_QWEN35_ROPE = {"rope_parameters": {"mrope_interleaved": True, "mrope_section": [1, 1, 2],
                                    "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                                    "type": "default", "rope_type": "default"}}

ARCHES = {
    "qwen4_moe": {
        "model": AutoModelForImageTextToText,
        "repo": "Qwen/Qwen4-35B-A3B",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "structure": {"num_hidden_layers": 8, "num_attention_heads": 16, "num_key_value_heads": 2,
                      "head_dim": 64, "linear_num_key_heads": 4, "linear_num_value_heads": 8,
                      "linear_key_head_dim": 32, "linear_value_head_dim": 32, "num_experts": 32,
                      "num_experts_per_tok": 8, "moe_intermediate_size": 128,
                      "shared_expert_intermediate_size": 128, "hc_lowrank": 32, "ple_embed_dim": 32,
                      "ngram_vocab_size_base": 512, "split_ngram_parts": 128, "ple_layer_ids": [2],
                      "max_position_embeddings": 4096,
                      "eos_token_id": 1, "bos_token_id": 0, "pad_token_id": 2,
                      "layer_types": (["linear_attention"] * 3 + ["indexed_attention"]) * 2},
        "vision": {"hidden_size": 32, "depth": 2, "out_hidden_size": 32,
                   "intermediate_size": 32, "num_attention_heads": 4},
        "mtp": _qwen4_mtp,
        # the rope block (mrope section, partial rotary) the MTP drafter validates strictly; it must
        # scale with head_dim, so it stays here. output_gate_type and the PLE shard count come from
        # the fetched config instead
        "patch": {"rope_parameters": {"mrope_interleaved": True, "mrope_section": [3, 3, 2],
                                      "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                                      "type": "default", "rope_type": "default"}},
    },
    "qwen3_5": {
        "model": AutoModelForImageTextToText,
        # the converter's qwen vocab path hash-checks the tokenizer, so the real one is needed
        "repo": "Qwen/Qwen3.5-27B",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "structure": dict(_QWEN35),
        "vision": {"hidden_size": 32, "depth": 2, "out_hidden_size": 32,
                   "intermediate_size": 32, "num_attention_heads": 4},
        "mtp": _qwen35_mtp,
        "patch": dict(_QWEN35_ROPE),
    },
    "qwen3_5_moe": {
        "model": AutoModelForImageTextToText,
        "repo": "Qwen/Qwen3.5-35B-A3B",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "structure": {**_QWEN35, "num_experts": 32, "num_experts_per_tok": 8},
        "vision": {"hidden_size": 32, "depth": 2, "out_hidden_size": 32,
                   "intermediate_size": 32, "num_attention_heads": 4},
        "mtp": _qwen35_mtp,
        "patch": dict(_QWEN35_ROPE),
    },
    "gemma4": {
        "model": AutoModelForImageTextToText,
        # the -it variant: same config as the base, plus the chat template the resume tests need
        "repo": "google/gemma-4-26B-A4B-it",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "structure": {"num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 4,
                      "head_dim": 32, "global_head_dim": 64, "num_global_key_value_heads": 2,
                      "layer_types": ["sliding_attention", "full_attention"] * 2,
                      "sliding_window": 1024, "num_experts": 32, "top_k_experts": 8,
                      "enable_moe_block": True, "attention_k_eq_v": True,
                      "tie_word_embeddings": True, "hidden_size_per_layer_input": 0,
                      "vocab_size_per_layer_input": 32, "rms_norm_eps": 1e-6,
                      # the full-attention layers carry the global head dim and kv-head count;
                      # the 32-layer default's overrides name layers this model does not have
                      "per_layer_config": {"1": {"head_dim": 64, "num_key_value_heads": 2},
                                           "3": {"head_dim": 64, "num_key_value_heads": 2}},
                      "max_position_embeddings": 4096,
                      "eos_token_id": 1, "bos_token_id": 2, "pad_token_id": 0},
        # the repo's config states vision rope "default", which the transformers builder rejects;
        # mlx-vlm applies axial rope unconditionally, so "axial" is the same behaviour and builds
        "vision": {"hidden_size": 32, "intermediate_size": 32, "num_hidden_layers": 2,
                   "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 32,
                   "out_hidden_size": 32,
                   "rope_parameters": {"rope_theta": 100.0, "rope_type": "axial"}},
        "mtp": None,
    },
    "llama": {
        "model": AutoModelForCausalLM,
        "repo": "huggyllama/llama-7b",
        "architectures": ["LlamaForCausalLM"],
        "structure": {"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                      "rms_norm_eps": 1e-5, "max_position_embeddings": 4096},
        "mtp": None,
        "ple_shards": None,
    },
}


def _config(model_type: str, spec: dict):
    """The family's real config shrunk to test scale, in precedence order: generic transformers
    defaults, then the real config.json's values over them, then the ARCHES structure over that.
    The width keys shrink off whatever the real config states."""
    repo = _repo(model_type, spec)
    cfg = AutoConfig.for_model(model_type)
    section = getattr(cfg, "text_config", cfg)
    for target in (section, cfg):
        # gemma4 declares head_dim per layer; the tiny model is uniform, so allow the global view
        target.allow_global_per_layer_attribute_access = True
    real = _fetch_config(model_type, repo) if repo else {}
    _apply_real(cfg, section, real)
    for target in (section, cfg):
        for key in WIDTHS:
            if hasattr(target, key):
                setattr(target, key, BASE_WIDTH)
    for key, value in spec["structure"].items():
        setattr(section, key, value)
    if repo:
        # the GGUF converter rejects a tokenizer wider than vocab_size, so the tiny vocab must
        # cover the real tokenizer's ids
        _fetch_tokenizer(model_type, repo)
        section.vocab_size = _vocab_size(model_type)
    else:
        section.vocab_size = _SYNTH_VOCAB
    _apply_vision(cfg, spec, real)
    cfg.architectures = spec["architectures"]
    return cfg


def _init(model) -> None:
    """Random weights with the few conventions the transforms need: ``A_log`` drawn in a range
    whose ``-exp`` stays bf16-representable (the GGUF converter stores ``-exp(A_log)``; flow
    recovers it with ``log(-v)``, so any finite value round-trips), config-backed buffers left at
    the tree's values.

    Re-seeded and ordered so the base weights are identical with and without an attached MTP head:
    the head's own construction consumes RNG, and mtp.* names sort last, so the base parameters
    draw the same values in either checkpoint -- an MTP checkpoint is the base one plus a head."""
    set_seed(42)
    with torch.no_grad():
        order = sorted(model.named_parameters(),
                       key=lambda item: (item[0].startswith("mtp."), item[0]))
        for name, param in order:
            if any(b in name for b in BACKED):
                continue
            if name.endswith("A_log"):
                param.uniform_(-4.0, 1.0)        # -exp(A_log) must stay bf16-representable
            elif name.endswith("dt_bias"):
                param.normal_(1.0, 0.3)
            elif "norm" in name and name.endswith("weight"):
                param.normal_(1.0, 0.1)
            elif name.endswith("bias"):
                param.normal_(0.0, 0.02)
            else:
                torch.nn.init.normal_(param, mean=0, std=0.02)


def _expand_ple(state: dict, parts: int) -> None:
    """The PLE table is one tensor in transformers' state dict; the HF checkpoint stores it as
    ``parts`` row shards. Cut it the way mlx-vlm's ShardedEmbedding does (divmod, first ``rem``
    shards one row wider)."""
    suffix = ".ple.ple_embedding.ngram_embedding.weight"
    for name in [k for k in state if k.endswith(suffix)]:
        table = state.pop(name)
        rows = (table.shape[0] + parts - 1) // parts
        prefix = name.removesuffix(".weight")
        for part in range(parts):
            state[f"{prefix}.shard_{part}.weight"] = table[part * rows:(part + 1) * rows].contiguous()


def _save_tokenizer(out: Path) -> int:
    """A tokenizer that encodes arbitrary text: the 256 byte-fallback tokens carry any byte, and
    three specials plus unk sit at the low ids the config's special tokens name, so a chat-template
    prompt tokenizes to valid ids on both sides. byte-fallback BPE with an empty Sequence decoder
    -- the shape the GGUF converter's LlamaHfVocab path accepts, so no pre-tokenizer hash detection
    runs on it. Returns the vocab size the config must state."""
    tokens = ["<tok_0>", "<tok_1>", "<tok_2>", "[UNK]"] + [f"<0x{i:02x}>" for i in range(256)]
    (out / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": None, "pre_tokenizer": None, "post_processor": None,
        "decoder": {"type": "Sequence", "decoders": []},
        "model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(tokens)},
                  "merges": [], "byte_fallback": True,
                  # the default "##" continuation prefix lands in the vocab as an extra id, which
                  # the converter's vocab-width check then rejects
                  "continuing_subword_prefix": ""}}))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        "eos_token": "<tok_1>", "bos_token": "<tok_0>", "pad_token": "<tok_2>"}))
    return len(tokens)


def generate(model_type: str, out: str | Path, mtp: bool = False) -> Path:
    """Write a tiny checkpoint for ``model_type`` (a transformers model type) to ``out``.
    ``mtp`` attaches the MTP head where the architecture has one."""
    spec = ARCHES[model_type]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = _config(model_type, spec)
    conf = cfg.to_dict()
    section = conf.get("text_config", conf)
    for target in (conf, section):
        target.pop("allow_global_per_layer_attribute_access", None)
    section.update(spec.get("patch", {}))
    # split_ngram_parts rides in from the real config merge; the spec key is the fallback
    ple_shards = section.get("split_ngram_parts") or spec.get("ple_shards")
    (out / "config.json").write_text(json.dumps(conf, indent=2))

    set_seed(42)
    model = spec["model"].from_config(cfg, dtype=torch.bfloat16)
    if mtp and spec["mtp"]:
        spec["mtp"](model, cfg)
    _init(model)

    state = {n: v.detach().cpu().contiguous() for n, v in model.state_dict().items()}
    if section.get("tie_word_embeddings", False):
        # a tied head shares storage with the embedding; save_file rejects shared tensors, and a
        # tied checkpoint carries no head key -- the loader re-ties from the config
        state.pop("lm_head.weight", None)
    if ple_shards:
        _expand_ple(state, ple_shards)
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})

    repo = _repo(model_type, spec)
    if repo:
        _copy_assets(_fetch_tokenizer(model_type, repo), out)
    else:
        _save_tokenizer(out)
    return out


# q4 affine -- the settings do not matter, only that the checkpoint reloads to the layers they
# describe; group_size 32 is mlx's smallest and divides the tiny widths
QUANT = {"group_size": 32, "bits": 4, "mode": "affine"}


def _can_quant(path, module):
    """Mirror mlx-vlm's load predicate so the quantized checkpoint reloads to the same layers: a
    quantizable module, not vision, weight size divisible by 64 (mlx-vlm skips the rest)."""
    if "vision_tower" in path or not hasattr(module, "to_quantized"):
        return False
    return hasattr(module, "weight") and module.weight.size % 64 == 0


def to_gguf(arch: str, src: str | Path, out: str | Path, outtype: str) -> Path:
    """Convert a generated checkpoint to GGUF with the llama.cpp converter. ``outtype`` is the
    converter's own (f32/f16/bf16/q8_0/tq1_0/tq2_0); it has no q4, so ``q4`` converts to bf16
    first and rewrites the 2D tensors to Q4_0 with gguf-py. A vision architecture also gets its
    tower as ``mmproj-<outtype>.gguf`` beside the file, which is how flow finds it."""
    src, out = Path(src), Path(out)
    if outtype == "q4":
        bf16 = out.with_name(out.stem + ".bf16.gguf")
        _convert(arch, src, bf16, "bf16")
        _to_q4(bf16, out)
        bf16.unlink()
        return out
    _convert(arch, src, out, outtype)
    # the tower only needs an mmproj when flow carries it over GGUF -- gemma4's is no-vision.
    # gate on the source checkpoint's own vision tensors: the gguf's vision comes from the mmproj,
    # so checking the gguf here would be circular
    from flow.inspect import inspect
    if ARCHES[arch].get("vision") and inspect(str(src)).vision.names:
        _convert(arch, src, out.with_name(f"mmproj-{outtype}.gguf"), outtype, mmproj=True)
    return out


def _has_mtp(src: Path) -> bool:
    from safetensors import safe_open
    with safe_open(str(src / "model.safetensors"), framework="np") as f:
        return any(k.startswith("mtp.") for k in f.keys())


def _convert(arch: str, src: Path, out: Path, outtype: str, mmproj: bool = False) -> Path:
    import subprocess
    import sys
    cmd = [sys.executable, str(converter()),
           str(src.resolve()), "--outtype", outtype, "--outfile", str(out.resolve())]
    if mmproj:
        cmd.append("--mmproj")          # the tower extraction takes no MTP flags
    elif ARCHES[arch]["mtp"] and not _has_mtp(src):
        # the config declares an MTP head the checkpoint does not carry; the converter errors on
        # that mismatch unless told to skip the head
        cmd.append("--no-mtp")
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=CONVERTER_DIR)
    if r.returncode != 0:
        raise RuntimeError(f"conversion to {out.name} failed: {r.stderr.strip()[-400:]}")
    return out


def _to_q4(src: Path, out: Path) -> None:
    """Rewrite a bf16 GGUF to Q4_0: 2D tensors whose last dim is a multiple of 32 get quantized,
    the rest (norms, 1D, odd shapes) stay bf16."""
    import sys
    import numpy as np
    sys.path.insert(0, str(CONVERTER_DIR / "gguf-py"))
    from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter
    from gguf.quants import dequantize, quantize

    reader = GGUFReader(str(src))
    writer = GGUFWriter(str(out), reader.fields["general.architecture"].contents())
    for key, field in reader.fields.items():
        # the writer adds the GGUF.* header fields and the architecture itself
        if not key.startswith("GGUF.") and key != "general.architecture":
            writer.add_key_value(key, field.contents(), field.types[0],
                                 field.types[-1] if field.types else None)
    for t in reader.tensors:
        # the reader's shape is the stored (reversed) dims; its data is the logical numpy shape
        shape = tuple(int(s) for s in reversed(t.shape))
        if t.tensor_type == GGMLQuantizationType.BF16 and len(shape) == 2 and shape[-1] % 32 == 0:
            data = dequantize(t.data, t.tensor_type).astype(np.float32)
            writer.add_tensor(t.name, quantize(data, GGMLQuantizationType.Q4_0),
                              raw_dtype=GGMLQuantizationType.Q4_0)
        else:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def quantize(src: str | Path, dst: str | Path) -> Path:
    """Quantize a bf16 mlx checkpoint to q4 affine, writing an HF directory to ``dst``."""
    src, dst = Path(src), Path(dst)
    net, _ = mlx_vlm.utils.load(str(src))
    net.eval()
    nn.quantize(net, class_predicate=_can_quant, **QUANT)
    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization"] = dict(QUANT)
    dst.mkdir(parents=True, exist_ok=True)
    mlx_vlm.utils.save_weights(dst, net)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    _copy_assets(src, dst)
    return dst