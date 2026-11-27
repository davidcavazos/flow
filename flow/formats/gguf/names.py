"""Where each tensor lands in the model tree, and what the loader does to it on the way.

The tree is mlx-vlm's, and it is spelled the way *Hugging Face* spells names. A GGUF file writes
them the way llama.cpp does, so the map is a table of file name -> tree path, and it lives in
``models/<arch>.py``. gguf-py's map is the same table in the other direction (HF name -> llama.cpp
name), used for an architecture flow has no table for. An architecture with neither has nothing to
rename: the file already writes the names the tree wants.

The ops are data too -- ``models/<arch>.py`` carries them, ``flow.ops`` runs them. A reorder's
parameters are the tiling the converter used, so they are completed here from the config.
"""

from gguf.constants import MODEL_ARCH_NAMES
from gguf.tensor_mapping import get_tensor_name_map

from . import models


def build(arch: str, metadata: dict, names: tuple, config: dict) -> tuple[dict, str]:
    """``({file name: (tree path, ops)})``, and who supplied the map."""
    module = models.get(arch)
    table, root = getattr(module, "NAME_MAP", {}), getattr(module, "ROOT_MAP", {})
    prefix, op_table = getattr(module, "PREFIX", ""), getattr(module, "OPS", {})
    reorder = getattr(module, "REORDER", {})
    tmap = gguf_map(arch, metadata) if not table and not root else None
    aliased = {canon: key for key, (_t, canon) in tmap.mapping.items() if key != canon} \
        if tmap else {}
    # the tiling factor the converter used, for the reorder's parameters
    k = config.get("linear_num_key_heads")
    r = (config.get("linear_num_value_heads") or 0) // k if k else 1
    out = {}
    for name in names:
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
        if r > 1 and suffix in reorder:
            axis, hd, front = reorder[suffix]
            front = 2 * config["linear_key_head_dim"] * k if front == "2kd" else front
            ops.append(("reorder", axis, hd, front, k, r))
        out[name] = (prefix + path, tuple(ops))
    source = "flow's table" if (table or root) else \
        f"gguf-py's map ({len(aliased)} aliased)" if tmap else "the file's own names"
    return out, source


def gguf_map(arch: str, metadata: dict):
    """gguf-py's map for an architecture it can name, or None."""
    if arch not in MODEL_ARCH_NAMES:
        return None
    return get_tensor_name_map(getattr(MODEL_ARCH, arch.upper()), metadata[f"{arch}.block_count"])
