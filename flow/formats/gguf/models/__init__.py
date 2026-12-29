"""Architecture-specific facts, one file per architecture, named by its GGUF architecture string.

An architecture with no file here is the normal case: it runs on the generic path (flow's config
builder, gguf-py's name map, flow's tokenizer builder). A file exists to fill any of these, all
optional:

``KEYS`` / ``DERIVED`` / ``DEFAULTS``
    Config keys: a metadata suffix to read, arithmetic over the metadata, and what the file cannot
    state at all. ``fix_config(config, metadata, spec)`` corrects what neither expresses.
``NAME_MAP`` / ``ROOT_MAP``
    File name -> model tree path, for the numbered per-layer suffixes and the unnumbered tensors.
``PREFIX``
    A prefix the tree wants on every name (a wrapper model keeps the text model under one).
``OPS`` / ``REORDER`` / ``SWAP`` / ``FUSED``
    What the loader does to a tensor's bytes on the way in: a layout op, the converter's row
    permutation, the rope interleaving to undo, and the file tensors stacked into one module.
``SPLIT`` / ``SPLIT_ROWS`` / ``SHARD_TABLE`` / ``split_rows`` / ``split_axis`` / ``shard_table``
    The reverse of ``FUSED``: a stacked tensor cut into its landings, their config expressions for
    row counts, and a flat table cut into the row shards the tree keeps it in.
``MODEL_TYPE``
    The mlx-vlm module to build, when the config's own name is not one.
``CHECKPOINTS`` / ``CHECKPOINT_CLOSE``
    Whether the prefix cache can serve the architecture, and the marker its template ends a turn
    with.
``MTP_SPECIAL`` / ``MTP_SPLIT``
    The nextn block's exceptions: tensors the drafter names differently, and the fused projection
    the drafter wants split.

Everything here is data or a small function; :func:`get` reads the directory.

An architecture may instead carry a generated ``<arch>.json`` (from
``flow generate-gguf-arch``): :func:`get` builds a namespace from its ``rules`` and merges the
``custom`` module it declares (callables -- ``split_rows``, ``shard_table``, ``fix_config``,
``DERIVED`` lambdas -- and any fact the generator cannot derive; the custom module's attributes
win). The hand-written ``<arch>.py`` remains the fallback for architectures without a JSON.
"""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace


_loaded: dict = {}


def _derived_lambda(expr: str):
    """A generated DERIVED expression string -> ``lambda m, p: ...``, evaluated in a restricted
    namespace (no builtins; only ``m``/``p`` and arithmetic/subscripts are reachable)."""
    code = compile(expr, "<derived>", "eval")

    def fn(m, p):
        return eval(code, {"__builtins__": {}}, {"m": m, "p": p})
    return fn


def _split_rows_lambda(expressions: dict):
    """Generated row expressions -> the existing ``split_rows(suffix, config)`` interface."""
    codes = {suffix: compile(expr, "<split-rows>", "eval")
             for suffix, expr in expressions.items()}

    def split_rows(suffix, config):
        code = codes.get(suffix)
        if code is None:
            return 0
        return eval(code, {"__builtins__": {}}, {"c": config})
    return split_rows


def _shard_table_lambda(rules: dict, arch: str):
    """Generated shard rules -> the existing ``shard_table`` callable interface."""
    def shard_table(name, shape, metadata, config):
        rule = rules.get(name)
        if rule is None or shape is None:
            return None
        layers = metadata.get(f"{arch}.{rule['layer']}") or []
        if not layers:
            return None
        layer = int(layers[rule.get("layer_index", 0)])
        parts = int(config[rule["parts"]])
        axis = rule.get("axis", 0)
        base, remainder = divmod(int(shape[axis]), parts)
        return [(rule["target"].format(layer=layer, shard=j),
                 base + (1 if j < remainder else 0)) for j in range(parts)]
    return shard_table


def get(arch: str):
    """The module (or namespace) for an architecture, or None when the directory has nothing for
    it. Loaded on first use, one architecture at a time: a file that fails to import breaks its own
    architecture, not the ones that work."""
    if arch not in _loaded:
        _loaded[arch] = _load(arch)
    return _loaded[arch]


def _load(arch: str, directory: Path | None = None):
    """JSON rules + declared custom module when a ``<arch>.json`` exists, else the ``<arch>.py``
    module, else None. ``directory`` is injectable for tests; it defaults to this package."""
    directory = Path(directory) if directory is not None else Path(__path__[0])
    json_path = directory / f"{arch}.json"
    if json_path.exists():
        data = json.loads(json_path.read_text())
        rules = data.get("rules", {})
        namespace = SimpleNamespace(**rules)
        # a generated DERIVED is an expression string; make it callable before the custom merge
        derived = rules.get("DERIVED")
        if isinstance(derived, dict):
            setattr(namespace, "DERIVED",
                    {k: _derived_lambda(v) if isinstance(v, str) else v for k, v in derived.items()})
        split_rows = rules.get("SPLIT_ROWS")
        if isinstance(split_rows, dict):
            setattr(namespace, "split_rows", _split_rows_lambda(split_rows))
        shard_table = rules.get("SHARD_TABLE")
        if isinstance(shard_table, dict):
            setattr(namespace, "shard_table", _shard_table_lambda(shard_table, arch))
        if data.get("custom"):
            custom = importlib.import_module(f"{__name__}.{data['custom'][:-3]}")
            for name in dir(custom):
                if name.startswith("_"):
                    continue
                value = getattr(custom, name)
                existing = getattr(namespace, name, None)
                # a rule table the custom module curates (OPS, NAME_MAP, ...): merge row-wise, so a
                # curated row extends the generated table instead of replacing it wholesale -- the
                # custom row wins on a key the two share, the generated rows otherwise stand
                if isinstance(existing, dict) and isinstance(value, dict):
                    setattr(namespace, name, {**existing, **value})
                else:
                    setattr(namespace, name, value)
        return namespace
    path = directory / f"{arch}.py"
    return importlib.import_module(f"{__name__}.{arch}") if path.exists() else None