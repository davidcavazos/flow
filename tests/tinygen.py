"""Generate tiny random checkpoints from mlx-vlm's own config and tree, so the supported-model
tests need no external tiny-random download.

The tree mlx-vlm builds is saved under the HF names the llama.cpp converter reads (the inverse of
flow's name map), with a synthetic tokenizer: the tests compare logits on token ids, so a gibberish
vocab is enough as long as flow and the baseline share it. A generated checkpoint is a real model
of the same architecture at test scale -- same transforms (reorder, expert fusion, ngram sharding),
same tree -- so it exercises the GGUF and quantized paths the tiny-random files exercise.

Per architecture, ``ARCHES`` states how to shrink mlx-vlm's config and how the tree's parameter
names map to the HF names; everything else is shared.
"""

import dataclasses
import importlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from mlx.utils import tree_flatten
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from flow.runtime import tree

# config-backed buffers: integer tensors the config states, not weights -- saved with the tree's
# own (config-derived) values and dtype, never randomized
BACKED = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")

# the shrunk dimensions a tiny model uses, by config key. Structure keys (layer count, expert
# count, shard count, layer types) are set per arch below; widths are shrunk so the tree is small.
WIDTHS = {"hidden_size": 8, "intermediate_size": 32, "moe_intermediate_size": 128,
          "shared_expert_intermediate_size": 128, "head_dim": 64, "vocab_size": 512,
          "max_position_embeddings": 1024, "linear_key_head_dim": 32, "linear_value_head_dim": 32,
          "ple_embed_dim": 16, "ngram_vocab_size_base": 512}


def _qwen4_map(name: str) -> str | None:
    """mlx-vlm tree path -> HF name. Expert stacks are fused (gate+up on axis 1), the ngram table
    is spelled ``shard_N`` (not ``shards.N``), and the wrapper prefix is HF's. Returns None for
    names handled by the expert fusion pass."""
    if name == "language_model.lm_head.weight":
        return "lm_head.weight"
    n = name
    if n.startswith("language_model.model."):
        n = "model.language_model." + n[len("language_model.model."):]
    return re.sub(r"\.shards\.(\d+)\.weight", r".shard_\1.weight", n)


def _llama_map(name: str) -> str:
    """llama's tree nests under ``language_model.`` but the HF checkpoint does not; strip it."""
    return name[len("language_model."):] if name.startswith("language_model.") else name


ARCHES = {
    "qwen4_moe": {
        "config": "mlx_vlm.models.qwen4_moe.config",
        "arch": "qwen4exp",                       # flow's GGUF architecture name
        "architectures": ["Qwen4MoeForConditionalGeneration"],  # the converter's registered name
        "structure": {"num_hidden_layers": 8, "num_attention_heads": 16, "num_key_value_heads": 2,
                      "linear_num_key_heads": 4, "linear_num_value_heads": 8, "num_experts": 32,
                      "num_experts_per_tok": 8, "hc_lowrank": 4, "split_ngram_parts": 128,
                      "ple_layer_ids": [2],
                      "eos_token_id": 1, "bos_token_id": 0, "pad_token_id": 2,
                      "layer_types": (["linear_attention"] * 3 + ["indexed_attention"]) * 2},
        "map": _qwen4_map,
        "fuse_experts": True,                     # switch_mlp.{gate,up}_proj -> experts.gate_up_proj
    },
    "llama": {
        "config": "mlx_vlm.models.llama.config",
        "arch": "llama",
        "architectures": ["LlamaForCausalLM"],
        "flat": True,                             # a flat config, not a text/vision wrapper
        "structure": {"model_type": "llama", "rms_norm_eps": 1e-5, "num_hidden_layers": 2,
                      "num_attention_heads": 4, "num_key_value_heads": 2},
        "map": _llama_map,
    },
}


def _config(arch: str, spec: dict) -> dict:
    """mlx-vlm's own config dataclass for the architecture, shrunk to test scale."""
    mod = importlib.import_module(f"{spec['config']}")
    text = {**WIDTHS, **spec["structure"]}
    if spec.get("flat"):
        mc = mod.ModelConfig(**{k: v for k, v in text.items()
                                if k in {f.name for f in dataclasses.fields(mod.ModelConfig)}})
    else:
        tc = mod.TextConfig(**{k: v for k, v in text.items()
                               if k in {f.name for f in dataclasses.fields(mod.TextConfig)}})
        mc = mod.ModelConfig(text_config=tc)
    d = dataclasses.asdict(mc)

    def clean(section):
        # transformers validates its config dataclasses strictly and rejects None for a typed field;
        # drop the None values so each falls back to the dataclass default
        return {k: (clean(v) if isinstance(v, dict) else v) for k, v in section.items()
                if v is not None}
    d = clean(d)
    d["tie_word_embeddings"] = False              # qwen4 keeps a separate lm_head
    d["architectures"] = spec["architectures"]
    d["model_type"] = spec["config"].split(".")[-2]
    return d


def _init(name: str, value) -> torch.Tensor:
    """Random weights with the few conventions the transforms need: ``A_log`` zeroed (its
    ``log_negate`` would NaN otherwise), config-backed buffers left at the tree's values."""
    a = np.array(value)
    if any(b in name for b in BACKED):
        return torch.from_numpy(a)
    if name.endswith("A_log"):
        a[:] = 0
    elif name.endswith("dt_bias"):
        a[:] = 1
    elif name.endswith("bias"):
        a[:] = 0
    else:
        a[:] = np.random.default_rng(42).normal(0, 0.02, a.shape)
    return torch.from_numpy(a).to(torch.bfloat16)


def _save_tokenizer(out: Path, vocab_size: int, eos: int, bos: int, pad: int) -> None:
    """A gibberish tokenizer: ``vocab_size`` placeholder tokens, a one-line chat template, and the
    config's special ids. Shared by flow and the baseline, so the ids they compare are identical."""
    tokens = [f"<tok_{i}>" for i in range(vocab_size - 1)] + ["[UNK]"]   # max id < vocab_size
    tok = Tokenizer(WordLevel(vocab={t: i for i, t in enumerate(tokens)}, unk_token="[UNK]"))
    tok.save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        "eos_token": f"<tok_{eos}>", "bos_token": f"<tok_{bos}>", "pad_token": f"<tok_{pad}>"}))


def generate(model_type: str, out: str | Path, **overrides) -> Path:
    """Write a tiny checkpoint for ``model_type`` (an mlx-vlm module) to ``out`` and return it."""
    spec = ARCHES[model_type]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = _config(model_type, spec)
    cfg.get("text_config", cfg).update(overrides.pop("text", {}))

    _mod, _nested, model = tree.build(model_type, cfg, spec["arch"])
    flat = dict(tree_flatten(model.parameters()))

    state = {}
    if spec.get("fuse_experts"):
        for li in {int(m.group(1)) for m in
                   (re.match(r"language_model\.model\.layers\.(\d+)\.", k) for k in flat) if m}:
            p = f"language_model.model.layers.{li}.mlp.switch_mlp."
            gate, up = np.array(flat[p + "gate_proj.weight"]), np.array(flat[p + "up_proj.weight"])
            down = np.array(flat[p + "down_proj.weight"])
            hf = f"model.language_model.layers.{li}.mlp.experts."
            state[hf + "gate_up_proj"] = torch.from_numpy(
                np.concatenate([gate, up], axis=1)).to(torch.bfloat16)
            state[hf + "down_proj"] = torch.from_numpy(down).to(torch.bfloat16)
    for name, value in flat.items():
        if ".mlp.switch_mlp." in name:
            continue
        state[spec["map"](name)] = _init(name, value)

    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})
    tc = cfg.get("text_config", cfg)
    _save_tokenizer(out, tc["vocab_size"], tc.get("eos_token_id") or 1,
                    tc.get("bos_token_id") or 0, tc.get("pad_token_id") or 2)
    return out