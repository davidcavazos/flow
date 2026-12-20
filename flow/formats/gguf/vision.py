"""The vision tower a GGUF's mmproj file carries.

A multimodal model's GGUF holds text weights only; the vision tower ships beside it in a separate
``mmproj`` file (the converter's ``--mmproj``). This module finds that file next to the model
(:func:`find`), states what it carries -- the tower's config and the spec's vision facts
(:func:`facts`) -- and fills a built tree's vision tower from its tensors (:func:`load`).

The tower is the qwen3-vl ViT in every architecture flow supports, and the mmproj carries the
converter's qwen3-vl tensor names, so one map covers them all. mlx-kquant's loader already puts
every linear weight in the tree's (out, in) order; what is left is the conv patch embedding --
which the converter splits into its two temporal slices -- and the fixed names below.
"""

import os
from pathlib import Path

import mlx.core as mx
import mlx_kquant as kq

from flow.spec import Vision

from . import header

# the mmproj's per-block names -> the vision tower's, under ``vision_tower.blocks.{n}``
_BLOCK = {".attn_qkv.weight": ".attn.qkv.weight", ".attn_qkv.bias": ".attn.qkv.bias",
          ".attn_out.weight": ".attn.proj.weight", ".attn_out.bias": ".attn.proj.bias",
          ".ffn_up.weight": ".mlp.linear_fc1.weight", ".ffn_up.bias": ".mlp.linear_fc1.bias",
          ".ffn_down.weight": ".mlp.linear_fc2.weight", ".ffn_down.bias": ".mlp.linear_fc2.bias",
          ".ln1.weight": ".norm1.weight", ".ln1.bias": ".norm1.bias",
          ".ln2.weight": ".norm2.weight", ".ln2.bias": ".norm2.bias"}

# the merger: the converter numbers the two fusion layers 0 and 2 (the Qwen2VL convention)
_MERGER = {"mm.0": "merger.linear_fc1", "mm.2": "merger.linear_fc2"}

# the rest of the fixed names
_FIXED = {"v.post_ln.weight": "merger.norm.weight", "v.post_ln.bias": "merger.norm.bias",
          "v.patch_embd.bias": "patch_embed.proj.bias", "v.position_embd.weight": "pos_embed.weight"}

_PATCH = ("v.patch_embd.weight", "v.patch_embd.weight.1")

# the mmproj metadata keys the tower's config is built from
_CONFIG = {"depth": "clip.vision.block_count", "hidden_size": "clip.vision.embedding_length",
           "intermediate_size": "clip.vision.feed_forward_length",
           "num_heads": "clip.vision.attention.head_count",
           "patch_size": "clip.vision.patch_size",
           "spatial_merge_size": "clip.vision.spatial_merge_size",
           "out_hidden_size": "clip.vision.projection_dim",
           "layer_norm_eps": "clip.vision.attention.layer_norm_epsilon",
           "image_size": "clip.vision.image_size"}


def find(path) -> Path | None:
    """The mmproj file beside a model GGUF, or None. The convention is one ``mmproj*.gguf`` in the
    directory; with several, the one whose name shares the longest prefix with the model's wins,
    and a tie (or no overlap at all) leaves the tower unloaded rather than guessing. Unreadable
    entries (a broken symlink, say) are not candidates."""
    path = Path(path)
    candidates = sorted(p for p in path.parent.glob("mmproj*.gguf") if p.is_file())
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return None
    stem = path.stem.lower()
    ranked = sorted(((len(os.path.commonprefix([c.stem.lower().removeprefix("mmproj-"), stem])), c)
                     for c in candidates), reverse=True, key=lambda rc: (rc[0], str(rc[1])))
    if ranked[0][0] == 0 or (len(ranked) > 1 and ranked[1][0] == ranked[0][0]):
        return None
    return ranked[0][1]


def landing(name: str) -> str | None:
    """The tower path one of the converter's tensor names lands on, or None when flow does not know
    it. The one spelling of the map, so the load and the check cannot disagree."""
    if name in _FIXED:
        return f"vision_tower.{_FIXED[name]}"
    if name in _PATCH:
        return "vision_tower.patch_embed.proj.weight"     # stacked with its twin in load()
    parts = name.split(".")
    if name.startswith("v.blk.") and len(parts) == 5:
        suffix = "." + ".".join(parts[3:])
        return suffix in _BLOCK and f"vision_tower.blocks.{parts[2]}{_BLOCK[suffix]}"
    if len(parts) == 3 and ".".join(parts[:2]) in _MERGER:
        return f"vision_tower.{_MERGER['.'.join(parts[:2])]}.{parts[2]}"
    return None


def facts(path) -> tuple:
    """``(config, vision, unknown)`` for the mmproj at ``path``. ``config`` is what the tree builds
    the tower from and ``vision`` is the spec's Vision; both are None when
    this is not a tower flow can build, and ``unknown`` names the tensors it cannot place. The
    position-embedding count is derived: the converter round-trips it through ``image_size``.

    An unplaceable tensor turns the tower away here rather than failing the load on it.
    """
    try:
        meta, tensors = header.read(path)
    except Exception:
        return None, None, []
    if "clip.vision.block_count" not in meta:
        return None, None, []
    if any(key not in meta for key in _CONFIG.values()):
        return None, None, []          # another family's tower, which flow does not know how to build
    unknown = sorted(n for n in tensors if landing(n) is None)
    if unknown:
        return None, None, unknown
    config = {hf: meta[key] for hf, key in _CONFIG.items()}
    config["num_position_embeddings"] = (config["image_size"] // config["patch_size"]) ** 2
    config["deepstack_visual_indexes"] = [
        i for i, on in enumerate(meta.get("clip.vision.is_deepstack_layers", ())) if on]
    return config, Vision(names=tuple(sorted(tensors)),
                          bytes=sum(info[3] for info in tensors.values()), path=str(path)), []


def load(path) -> dict:
    """``{vision_tower path: array}`` from the mmproj file. A quantized tensor is dequantized --
    mmproj files are small and the tree's tower is stock."""
    arrays, codecs, _meta, _shapes = kq.load_gguf(str(path), True, [])
    for name, codec in list(codecs.items()):     # dequantize in place, the scales go with it
        stem = name.rsplit(".", 1)[0]
        arrays[name] = kq.dequantize(arrays[name], arrays[stem + ".scales"], codec, dtype=mx.float32)
        arrays.pop(stem + ".scales", None)
    weights = {}
    for name, w in arrays.items():
        where = landing(name)
        if where is not None:
            weights[where] = w
        elif name not in _PATCH:
            raise ValueError(f"{path}: unexpected mmproj tensor {name}")
    # the patch embedding: the converter stores the Conv3d as its two temporal slices,
    # (Co, Ci, P, P) each; the tree wants (Co, T, P, P, Ci)
    stacked = mx.stack([arrays[_PATCH[0]], arrays[_PATCH[1]]], axis=2)
    weights["vision_tower.patch_embed.proj.weight"] = stacked.transpose(0, 2, 3, 4, 1)
    return weights