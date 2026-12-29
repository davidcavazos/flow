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
win). Generated DERIVED rules may also be structured dictionaries with explicit validation.
Inspection residuals are errors unless the generated or custom module supplies the named rule.
The hand-written ``<arch>.py`` remains the fallback for architectures without a JSON.
"""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace


_loaded: dict = {}


class DerivedRuleError(ValueError):
    """A structured rule cannot be evaluated from the file's metadata."""


def _is_prime(value: int) -> bool:
    """Deterministic Miller-Rabin for the int64 values used by PLE metadata."""
    if value < 2:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % prime == 0:
            return value == prime
    d, shifts = value - 1, 0
    while d % 2 == 0:
        shifts += 1
        d //= 2
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % value == 0:
            continue
        x = pow(base, d, value)
        if x in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            x = x * x % value
            if x == value - 1:
                break
        else:
            return False
    return True


def _next_prime(value: int) -> int:
    value += 1
    while not _is_prime(value):
        value += 1
    return value


def _structured_derived(rule: dict):
    """Build a callable for a declarative, validated DERIVED rule."""
    kind = rule.get("kind")

    def fn(m, p):
        prefix = f"{p}."

        def key(suffix):
            return prefix + suffix

        def required(suffix):
            if key(suffix) not in m:
                raise DerivedRuleError(f"missing metadata {key(suffix)!r}")
            return m[key(suffix)]

        def positive(value, label):
            if type(value) is not int or value <= 0:
                raise DerivedRuleError(f"{label} must be a positive integer, got {value!r}")
            return value

        if kind == "metadata":
            suffix = rule["suffix"]
            if key(suffix) not in m:
                if rule.get("optional"):
                    return None
                raise DerivedRuleError(f"missing metadata {key(suffix)!r}")
            return m[key(suffix)]

        if kind == "first_nonzero":
            suffix = rule["suffix"]
            values = required(suffix)
            if not isinstance(values, (list, tuple)):
                raise DerivedRuleError(f"{key(suffix)!r} must be a list")
            nonzero = [value for value in values if value]
            if not nonzero:
                raise DerivedRuleError(
                    f"{key(suffix)!r} is all zero; the compression ratio is not recoverable")
            if any(type(value) is not int or value <= 0 for value in nonzero):
                raise DerivedRuleError(f"{key(suffix)!r} contains an invalid ratio")
            if any(value != nonzero[0] for value in nonzero[1:]):
                raise DerivedRuleError(f"{key(suffix)!r} contains inconsistent ratios")
            return nonzero[0]

        ple_keys = ("ple.layers", "ple.ngram_size", "ple.heads_per_ngram",
                    "ple.head_vocab_sizes", "ple.head_offsets",
                    "embedding_length_per_layer_input")
        if kind in ("ple_embed_dim", "prime_base"):
            if not any(key(suffix) in m for suffix in ple_keys):
                if rule.get("optional"):
                    return None
                raise DerivedRuleError("PLE metadata is missing")
            layers = required("ple.layers")
            if not layers:
                return None
            ngram_size = positive(required("ple.ngram_size"), "ple.ngram_size")
            heads_per_ngram = positive(required("ple.heads_per_ngram"), "ple.heads_per_ngram")
            ngram_heads = (ngram_size - 1) * heads_per_ngram
            if ngram_heads <= 0:
                raise DerivedRuleError("PLE has no n-gram heads")

            if kind == "ple_embed_dim":
                row_width = positive(required("embedding_length_per_layer_input"),
                                     "embedding_length_per_layer_input")
                # A valid PLE tree requires ple_embed_dim to be divisible by ngram_heads.
                # This product is exactly that divisible width; no floor is involved.
                return row_width * ngram_heads

            if len(layers) != 1:
                raise DerivedRuleError(
                    "prime-base derivation requires exactly one PLE layer")
            sizes = required("ple.head_vocab_sizes")
            offsets = required("ple.head_offsets")
            if not isinstance(sizes, (list, tuple)) or not isinstance(offsets, (list, tuple)):
                raise DerivedRuleError("PLE head sizes and offsets must be lists")
            if len(sizes) != ngram_heads or len(offsets) != ngram_heads:
                raise DerivedRuleError("PLE head metadata has the wrong number of entries")
            if any(type(value) is not int or value <= 0 for value in sizes):
                raise DerivedRuleError("PLE head sizes must be positive integers")
            total = 0
            for size, offset in zip(sizes, offsets):
                if type(offset) is not int or offset != total:
                    raise DerivedRuleError("PLE head offsets are not cumulative")
                total += size
            if not _is_prime(sizes[0]):
                raise DerivedRuleError("PLE head vocabulary does not start with a prime")
            # Choosing first_prime is a canonical base, not a claim to recover the checkpoint's
            # original integer. The tree starts at first_prime - 1, so its next prime is exactly
            # first_prime, including the 2/3 edge cases. Reject any other sequence rather than guessing.
            candidate = sizes[0] - 1
            expected = []
            for _ in sizes:
                candidate = _next_prime(candidate)
                expected.append(candidate)
            if expected != list(sizes):
                raise DerivedRuleError("PLE head sizes are not a consecutive prime sequence")
            return sizes[0]

        raise DerivedRuleError(f"unknown structured DERIVED rule {kind!r}")

    return fn


def _derived_lambda(rule):
    """Compile a generated expression or structured rule into ``lambda m, p``.

    Expression strings retain the restricted evaluator (no builtins; only ``m``/``p`` and
    arithmetic/subscripts are reachable). Structured rules perform explicit metadata validation.
    """
    if isinstance(rule, dict):
        return _structured_derived(rule)
    code = compile(rule, "<derived>", "eval")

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


def _check_residuals(data: dict, namespace, custom, json_path: Path):
    """Refuse a generated architecture whose inspection residual has no fallback."""
    residuals = data.get("residuals") or []
    if not residuals:
        return
    from flow.ggufgen.errors import ResidualRequired
    for residual in residuals:
        context = residual.get("context") or {}
        rule, key = context.get("rule"), context.get("key")

        def present(container):
            if container is None or not rule:
                return False
            value = getattr(container, rule, None)
            if key is None:
                return value is not None
            return isinstance(value, dict) and key in value

        if not present(namespace) and not present(custom):
            raise ResidualRequired(
                str(json_path), context,
                "retain the named custom rule or regenerate with tree/tokenizer inspection")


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
                    {k: _derived_lambda(v) if isinstance(v, (str, dict)) else v
                     for k, v in derived.items()})
        split_rows = rules.get("SPLIT_ROWS")
        if isinstance(split_rows, dict):
            setattr(namespace, "split_rows", _split_rows_lambda(split_rows))
        shard_table = rules.get("SHARD_TABLE")
        if isinstance(shard_table, dict):
            setattr(namespace, "shard_table", _shard_table_lambda(shard_table, arch))
        custom = None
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
        _check_residuals(data, namespace, custom, json_path)
        return namespace
    path = directory / f"{arch}.py"
    return importlib.import_module(f"{__name__}.{arch}") if path.exists() else None