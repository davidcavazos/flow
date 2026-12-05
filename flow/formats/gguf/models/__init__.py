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
``STREAMED``
    The tensors the store may take instead of keeping them resident: ``{name suffix: budget}``, a
    budget being ``"expert"`` (the expert stacks) or ``"ngram"`` (the n-gram table). An architecture with
    neither has no table, and everything it has is resident.
``MODEL_TYPE``
    The mlx-vlm module to use when the config names a nested text config instead.
``CHECKPOINTS``
    False for an architecture the prefix cache cannot serve; ``flow serve`` then runs it without
    checkpoints and says so. An architecture file that sets this says why in a comment.

Everything here is data or a small function; the registry below reads the directory.
"""

import importlib
import pkgutil

ARCHS = {m.name: importlib.import_module(f"{__name__}.{m.name}")
         for m in pkgutil.iter_modules(__path__)}


def get(arch: str):
    """The module for an architecture, or None."""
    return ARCHS.get(arch)
