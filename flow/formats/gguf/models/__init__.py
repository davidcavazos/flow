"""Architecture-specific fixes, one file per architecture, named by its GGUF architecture string.

An architecture with no file here is the normal case: it runs on the generic path (transformers'
torch-free config builder, gguf-py's name map, transformers' tokenizer builder). A file exists to
fill any of these, all optional:

``ARCH``
    The GGUF's own name for the architecture, for the metadata key prefix.
``build_config(metadata, names) -> dict``
    A config for an architecture the libraries cannot build without torch.
``fix_config(config) -> dict``
    A key a builder gets wrong, or cannot state.
``NAME_MAP`` / ``ROOT_MAP``
    File name -> model tree path, for the per-layer suffixes and the unnumbered tensors.
``PREFIX``
    A prefix the tree wants on every name (a wrapper model keeps the text model under one).
``OPS``
    Layout ops the loader runs on a tensor: suffix -> ``(op, *params)``.
``REORDER``
    Suffix -> ``(axis, head_dim, prefix_rows)``, the permutation the converter applied to this
    architecture's projections. The tiling factor and the prefix width come from the config.
``FUSED``
    Tree path -> the file suffixes that fill it, in the order the module wants the rows, for the one
    module the file writes as two tensors.
``SPLIT`` / ``split_rows(suffix, config)``
    The reverse: file suffix -> the suffixes stacked inside it, in stack order, and how many rows of
    the stack each one takes. A slice lands, and takes its ops, under its own suffix.
``MODEL_TYPE``
    The mlx-vlm module to use when the config names a nested text config instead.
``CHECKPOINTS``
    False for an architecture the prefix cache cannot serve; ``flow serve`` then runs it without
    checkpoints and says so. An architecture file that sets this says why in a comment.

Everything here is data or a small function; :func:`get` reads the directory.
"""

import importlib
from pathlib import Path

_loaded: dict = {}


def get(arch: str):
    """The module for an architecture, or None when the directory has no file for it. Imported on
    first use, one architecture at a time: a file that fails to import breaks its own architecture,
    not the ones that work."""
    if arch not in _loaded:
        path = Path(__path__[0]) / f"{arch}.py"
        _loaded[arch] = importlib.import_module(f"{__name__}.{arch}") if path.exists() else None
    return _loaded[arch]
