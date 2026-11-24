"""Where each tensor lands in the model tree.

The tree is mlx-vlm's, and it is spelled the way *Hugging Face* spells names. A GGUF file writes
them the way llama.cpp does, so the map is a table of file name -> tree path, and it lives in
``models/<arch>.py``. gguf-py's map is the other direction (HF name -> llama.cpp name), which is
the wrong way round here. An architecture with no table has nothing to rename: the file already
writes the names the tree wants, which is the normal case for an MLX checkpoint.
"""

from . import models


def build(arch: str, names: tuple) -> tuple[dict, str]:
    """``({file name: (tree path, ops)})``, and who supplied the map."""
    module = models.get(arch)
    table = getattr(module, "NAME_MAP", {})
    root, prefix, ops_table = getattr(module, "ROOT_MAP", {}), getattr(module, "PREFIX", ""), \
        getattr(module, "OPS", {})
    out = {}
    for name in names:
        suffix = "." + name.split(".", 2)[2] if name.startswith("blk.") else name
        if suffix in table:
            path = f"model.layers.{name.split('.')[1]}{table[suffix]}"
        elif name in root:
            path = root[name]
        else:
            path = name
        out[name] = (prefix + path, (ops_table[suffix],) if suffix in ops_table else ())
    return out, "flow's table" if (table or root) else "the file's own names"
