"""Build the synthetic, weightless checkpoint: a shrunk config, the real tokenizer assets, and a
tensor inventory (name -> shape, dtype) collected from the HF model class on the meta device.

No safetensors file is written; the converter's tensor indexing is patched to serve arange tensors
from this inventory instead. Width-like keys shrink (tinygen's list); structure keys -- layer
counts, expert counts, layer types, head counts -- stay.
"""

import json
import shutil
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests"))
import tinygen  # noqa: E402  (the width/structure key lists and config helpers)
import mtp  # noqa: E402  (the hand-rolled MTP head, shared with tinygen; top-level, no flow)

WIDTHS = tinygen.WIDTHS
FLOOR = tinygen.BASE_WIDTH
PLE_SUFFIX = ".ple.ple_embedding.ngram_embedding.weight"
# the config's dtype is the checkpoint's; the inventory only needs shapes and dtypes
DTYPE = torch.bfloat16


def build(model_dir: Path, shrink: int, out: Path) -> dict:
    """Write the synthetic checkpoint to ``out`` and return the inventory."""
    cfg = json.loads((model_dir / "config.json").read_text())
    section = cfg.get("text_config", cfg)
    for key in WIDTHS:
        for target in (cfg, section):
            if isinstance(target.get(key), int):
                target[key] = max(FLOOR, target[key] // shrink)

    out.mkdir(parents=True, exist_ok=True)
    _copy_assets(model_dir, out)

    # the converter rejects a tokenizer wider than the config's vocab_size
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(out), trust_remote_code=True)
    vocab = -(-len(tok) // 64) * 64
    for target in (cfg, section):
        if "vocab_size" in target:
            target["vocab_size"] = vocab
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    inventory = _inventory(cfg)
    (out / "ggufgen_inventory.json").write_text(json.dumps(inventory, indent=2))
    return inventory


def _copy_assets(src: Path, dst: Path) -> None:
    """Everything the resolver fetched except config and weights."""
    for item in sorted(src.iterdir()):
        if item.name == "config.json" or item.suffix in (".safetensors", ".bin") \
                or item.name.endswith(".index.json"):
            continue
        if item.is_dir():
            shutil.copytree(item, dst / item.name, dirs_exist_ok=True)
        else:
            shutil.copy(item, dst / item.name)


def _config(cfg: dict):
    """The shrunk config over transformers' generic defaults, tinygen's precedence."""
    from transformers import (AutoConfig, AutoModel, AutoModelForCausalLM,
                              AutoModelForImageTextToText)
    auto = AutoConfig.for_model(cfg["model_type"])
    section = getattr(auto, "text_config", auto)
    tinygen._apply_real(auto, section, cfg)
    auto.architectures = cfg.get("architectures")
    return auto, (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel)


def _inventory(cfg: dict) -> dict:
    """name -> {shape, dtype} from the HF model on the meta device (zero memory), then the PLE
    table expanded into the row shards the checkpoint format carries."""
    auto, autos = _config(cfg)
    model = None
    for auto_cls in autos:
        try:
            with torch.device("meta"):
                model = auto_cls.from_config(auto, dtype=DTYPE)
            break
        except Exception:
            model = None
    if model is None:
        raise RuntimeError(f"no transformers auto class builds {cfg.get('architectures')} on meta")

    # transformers builds no MTP head, but the checkpoint carries one and the converter exports it
    mtp.attach(model, cfg["model_type"])
    state = model.state_dict()
    section = cfg.get("text_config", cfg)
    if section.get("tie_word_embeddings", False):
        # a tied checkpoint carries no head key
        state.pop("lm_head.weight", None)

    inv = {name: {"shape": list(t.shape), "dtype": str(t.dtype)} for name, t in state.items()}
    _expand_ple(inv, section.get("split_ngram_parts") or 0)
    return {"auto": type(model).__name__, "tensors": inv}


def _expand_ple(inv: dict, parts: int) -> None:
    """Cut the PLE table into ``parts`` row shards, as the HF checkpoint stores it (divmod, first
    ``rem`` shards one row wider -- tinygen's rule)."""
    if not parts:
        return
    for name in [k for k in inv if k.endswith(PLE_SUFFIX)]:
        spec = inv.pop(name)
        rows_total = spec["shape"][0]
        rows = -(-rows_total // parts)
        prefix = name.removesuffix(".weight")
        for part in range(parts):
            count = min(rows, max(0, rows_total - part * rows))
            inv[f"{prefix}.shard_{part}.weight"] = {"shape": [count, *spec["shape"][1:]],
                                                    "dtype": spec["dtype"]}