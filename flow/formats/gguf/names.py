"""Where each tensor lands in the model tree, and what the loader does to it on the way.

The tree is mlx-vlm's, and it is spelled the way *Hugging Face* spells names. A GGUF file writes
them the way llama.cpp does, so the map is a table of file name -> tree path, and it lives in
``models/<arch>.py``. gguf-py's map is the same table in the other direction (HF name -> llama.cpp
name), used for an architecture flow has no table for. An architecture with neither has nothing to
rename: the file already writes the names the tree wants.

The ops are data too -- ``models/<arch>.py`` carries them, :mod:`flow.runtime.ops` runs them. A reorder's
parameters are the tiling the converter used, so they are completed here from the config.

A file can also stack two tensors into one, which is the map in reverse: ``SPLIT`` names the
stacked tensors and the landings inside them, each landing resolving like any other name and taking
as many rows as its geometry says.
"""

from gguf.constants import MODEL_ARCH_NAMES
from gguf.tensor_mapping import get_tensor_name_map

from flow.spec import Slice

from . import models


def build(arch: str, metadata: dict, names: tuple, config: dict,
          shapes: dict | None = None) -> tuple[dict, dict, str]:
    """``({file name: (tree path, ops)})``, the stacked tensors and their slices, and who supplied
    the map. ``shapes`` is ``{file name: shape}`` -- only the shard-table split needs it, to cut a
    flat table into the row shards the tree keeps it in."""
    module = models.get(arch)
    table, root = getattr(module, "NAME_MAP", {}), getattr(module, "ROOT_MAP", {})
    prefix, op_table = getattr(module, "PREFIX", ""), getattr(module, "OPS", {})
    reorder, split = getattr(module, "REORDER", {}), getattr(module, "SPLIT", {})
    swap = getattr(module, "SWAP", {})
    rows_of = getattr(module, "split_rows", lambda _suffix, _config: 0)
    axis_of = getattr(module, "split_axis", lambda _suffix: 0)
    shard_of = getattr(module, "shard_table", None)
    tmap = gguf_map(arch, metadata) if not table and not root else None
    aliased = {canon: key for key, (_t, canon) in tmap.mapping.items() if key != canon} \
        if tmap else {}
    # the tiling factor the converter used, for the reorder's parameters
    k = config.get("linear_num_key_heads")
    r = (config.get("linear_num_value_heads") or 0) // k if k else 1

    def resolve(name: str) -> tuple:
        """Where one file name lands in the tree, and the ops on the way there."""
        suffix = "." + name.split(".", 2)[2] if name.startswith("blk.") else name
        base = name[: -len(".weight")] if name.endswith(".weight") else name
        if table and suffix in table:
            path = f"model.layers.{name.split('.')[1]}{table[suffix]}"
        elif name in root:
            path = root[name]
        elif aliased.get(base):
            path = aliased[base]
        else:
            path = name
        ops = [op_table[suffix]] if suffix in op_table else []
        if suffix in swap:
            ops.append(("deinterleave", config[swap[suffix]]))
        if r > 1 and suffix in reorder:
            axis, hd, front = reorder[suffix]
            hd = config["linear_value_head_dim"] if hd == "vhd" else hd
            front = 2 * config["linear_key_head_dim"] * k if front == "2kd" else front
            ops.append(("reorder", axis, hd, front, k, r))
        return prefix + path, tuple(ops)

    out, stacked = {}, {}
    for name in names:
        suffix = "." + name.split(".", 2)[2] if name.startswith("blk.") else name
        if suffix not in split:
            # a flat table the tree keeps sharded: its slices land, the tensor itself does not
            if shard_of and (cuts := shard_of(name, (shapes or {}).get(name), metadata, config)):
                stacked[name] = tuple(
                    Slice(name=f"{name}#{j}", target=prefix + target, ops=(), rows=rows)
                    for j, (target, rows) in enumerate(cuts))
                continue
            out[name] = resolve(name)
            continue
        # a stacked tensor has no landing of its own: its slices do, and each carries the name of the
        # tensor it is stacked from, so the layout pass reads it as an ordinary tensor
        parts = []
        for landing in split[suffix]:
            sliced = name[: -len(suffix)] + landing
            path, ops = resolve(sliced)
            parts.append(Slice(name=sliced, target=path, ops=ops, rows=rows_of(landing, config),
                               axis=axis_of(suffix)))
        stacked[name] = tuple(parts)
    source = "flow's table" if (table or root) else \
        f"gguf-py's map ({len(aliased)} aliased)" if tmap else "the file's own names"
    return out, stacked, source


def gguf_map(arch: str, metadata: dict):
    """gguf-py's map for an architecture it can name, or None."""
    if arch not in MODEL_ARCH_NAMES:
        return None
    return get_tensor_name_map(getattr(MODEL_ARCH, arch.upper()), metadata[f"{arch}.block_count"])
