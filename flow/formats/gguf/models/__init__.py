"""Architecture-specific facts, one file per architecture, named by its GGUF architecture string.

An architecture with no file here is the normal case: it runs on the generic path (flow's config
builder, gguf-py's name map, flow's tokenizer builder). A file exists to fill any of these, all
optional:

``KEYS`` / ``DERIVED`` / ``DEFAULTS``
    Config keys: a metadata suffix to read, arithmetic over the metadata, and what the file cannot
    state at all. ``fix_config(config, metadata, names)`` corrects what neither expresses.
``NAME_MAP`` / ``ROOT_MAP``
    File name -> model tree path, for the numbered per-layer suffixes and the unnumbered tensors.
``PREFIX``
    A prefix the tree wants on every name (a wrapper model keeps the text model under one).
``OPS`` / ``REORDER`` / ``SWAP`` / ``FUSED``
    What the loader does to a tensor's bytes on the way in: a layout op, the converter's row
    permutation, the rope interleaving to undo, and the file tensors stacked into one module.
``SPLIT`` / ``split_rows`` / ``split_axis`` / ``shard_table``
    The reverse of ``FUSED``: a stacked tensor cut into its landings, and a flat table cut into the
    row shards the tree keeps it in.
``MODEL_TYPE``
    The mlx-vlm module to build, when the config's own name is not one.
``CHECKPOINTS`` / ``CHECKPOINT_CLOSE``
    Whether the prefix cache can serve the architecture, and the marker its template ends a turn
    with.
``MTP_SPECIAL`` / ``MTP_SPLIT``
    The nextn block's exceptions: tensors the drafter names differently, and the fused projection
    the drafter wants split.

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