"""Generate tiny random checkpoints from transformers, so the supported-model tests need no
external tiny-random download and no per-architecture name mapping.

transformers' runtime ``state_dict`` already carries the HF weight names (``experts.gate_up_proj``,
``shard_N``, ``model.language_model.*``), so a generated checkpoint is converter-ready with no
tree->HF rewriting. The config is transformers' own (``AutoConfig.for_model``), shrunk to test
scale. The tokenizer is synthetic: the tests compare logits on token ids, so a gibberish vocab is
enough as long as flow and the baseline share it.

What stays per architecture (``ARCHES``) is only what transformers cannot derive: the model class,
the converter's ``architectures`` name, the tiny model's structural shape (expert count, layer
types, PLE layer), the MTP attach (transformers has no MTP for these), and the PLE shard expansion.
"""

import json
import shutil
import urllib.request
from copy import deepcopy
from pathlib import Path

import mlx.nn as nn
import mlx_vlm
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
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

# config-backed buffers: integer tensors the config states, not weights -- left at the tree's
# values, never randomized
BACKED = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")

# each architecture's real config.json, cached so the (tiny) download happens once
CONFIG_CACHE = Path(__file__).parent / "models" / "_configs"
# each architecture's tokenizer assets, cached the same way
TOKENIZER_CACHE = Path(__file__).parent / "models" / "_tokenizers"


def _fetch_config(arch: str, repo: str) -> dict:
    """The architecture's real config.json from its HF repo, cached under tests/models/_configs --
    ~5 KB per model, versus the ~10-20 MB a tiny-random checkpoint needed."""
    cache = CONFIG_CACHE / f"{arch}.json"
    if not cache.exists():
        url = f"https://huggingface.co/{repo}/raw/main/config.json"
        with urllib.request.urlopen(url, timeout=30) as response:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(response.read())
    return json.loads(cache.read_text())


def _fetch_tokenizer(arch: str, repo: str) -> Path:
    """The architecture's tokenizer assets from its HF repo, cached under tests/models/_tokenizers.
    The GGUF converter needs the real tokenizer -- qwen4 hash-detects the pre-tokenizer and rejects
    a synthetic one -- so fetch it alongside the config rather than fake one."""
    cache = TOKENIZER_CACHE / arch
    if not (cache / "tokenizer_config.json").exists():
        cache.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=repo, local_dir=str(cache),
                          ignore_patterns=["*.safetensors", "*.bin", "*.gguf", "*.h5"])
    return cache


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
                      "eos_token_id": 1, "bos_token_id": 0, "pad_token_id": 2,
                      "layer_types": (["linear_attention"] * 3 + ["indexed_attention"]) * 2},
        "mtp": _qwen4_mtp,
        # the rope block (mrope section, partial rotary) the MTP drafter validates strictly; it must
        # scale with head_dim, so it stays here. output_gate_type and the PLE shard count come from
        # the fetched config instead
        "patch": {"rope_parameters": {"mrope_interleaved": True, "mrope_section": [3, 3, 2],
                                      "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                                      "type": "default", "rope_type": "default"}},
    },
    "llama": {
        "model": AutoModelForCausalLM,
        "architectures": ["LlamaForCausalLM"],
        "structure": {"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                      "rms_norm_eps": 1e-5},
        "mtp": None,
        "ple_shards": None,
    },
}


def _config(model_type: str, spec: dict):
    """transformers' own config for the architecture, shrunk to test scale."""
    cfg = AutoConfig.for_model(model_type)
    section = getattr(cfg, "text_config", cfg)
    for target in (section, cfg):
        for key in WIDTHS:
            if hasattr(target, key):
                setattr(target, key, BASE_WIDTH)
    for key, value in spec["structure"].items():
        setattr(section, key, value)
    cfg.architectures = spec["architectures"]
    return cfg


def _init(model) -> None:
    """Random weights with the few conventions the transforms need: ``A_log`` zeroed (its
    ``log_negate`` would NaN otherwise), config-backed buffers left at the tree's values."""
    with torch.no_grad():
        for name, param in sorted(model.named_parameters()):
            if any(b in name for b in BACKED):
                continue
            if name.endswith("A_log"):
                param.zero_()
            elif name.endswith("dt_bias"):
                param.fill_(1)
            elif "norm" in name and name.endswith("weight"):
                param.fill_(1 if "visual" in name or ".linear_attn.norm." in name else 0)
            elif name.endswith("bias"):
                param.zero_()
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


def _save_tokenizer(out: Path, vocab_size: int, eos: int, bos: int, pad: int) -> None:
    """A gibberish tokenizer: ``vocab_size`` placeholder tokens, a one-line chat template, and the
    config's special ids. Shared by flow and the baseline, so the ids they compare are identical."""
    tokens = [f"<tok_{i}>" for i in range(vocab_size - 1)] + ["[UNK]"]   # max id < vocab_size
    Tokenizer(WordLevel(vocab={t: i for i, t in enumerate(tokens)}, unk_token="[UNK]")).save(
        str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        "eos_token": f"<tok_{eos}>", "bos_token": f"<tok_{bos}>", "pad_token": f"<tok_{pad}>"}))


def generate(model_type: str, out: str | Path, mtp: bool = False) -> Path:
    """Write a tiny checkpoint for ``model_type`` (a transformers model type) to ``out``.
    ``mtp`` attaches the MTP head where the architecture has one."""
    spec = ARCHES[model_type]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = _config(model_type, spec)
    conf = cfg.to_dict()
    section = conf.get("text_config", conf)
    section.update(spec.get("patch", {}))
    ple_shards = spec.get("ple_shards")
    if spec.get("repo"):
        real = _fetch_config(model_type, spec["repo"]).get("text_config", {})
        section["output_gate_type"] = real["output_gate_type"]
        ple_shards = real["split_ngram_parts"]
    (out / "config.json").write_text(json.dumps(conf, indent=2))

    set_seed(42)
    model = spec["model"].from_config(cfg, dtype=torch.bfloat16)
    if mtp and spec["mtp"]:
        spec["mtp"](model, cfg)
    _init(model)

    state = {n: v.detach().cpu().contiguous() for n, v in model.state_dict().items()}
    if ple_shards:
        _expand_ple(state, ple_shards)
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})

    if spec.get("repo"):
        _copy_assets(_fetch_tokenizer(model_type, spec["repo"]), out)
    else:
        section = getattr(cfg, "text_config", cfg)
        _save_tokenizer(out, section.vocab_size, getattr(section, "eos_token_id", 1) or 1,
                        getattr(section, "bos_token_id", 0) or 0,
                        getattr(section, "pad_token_id", 2) or 2)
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