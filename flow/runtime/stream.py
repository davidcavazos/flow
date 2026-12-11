"""The streaming budgets: what can live on SSD, and what the caller allowed each kind to keep.

Both formats answer the same question the same way: the spec names the streamable tensors and the
budget each answers to (``expert``, ``ngram``), and the caller's flags set the budgets. The stores
read these numbers, so nothing format-specific happens past the spec.

A budget is clamped at both ends. Under the floor -- the smallest set a call can route through, since
a call routes ``top_k`` of a stack and needs somewhere to land them -- it is raised to the floor, so
zero means the floor and not nothing. Over the size of the set it is lowered to the set, and a budget
that covers the set is full residency: nothing streams, and the budget allocates nothing it will not
use. A negative budget asks for full residency outright. (mlx-vlm reads its own zero as full
residency; flow's zero is the floor, so the clamp happens here, before mlx-vlm sees the number.)

One definition, used by the stores, the run guard, the server's ledger and ``flow inspect``, so the
four cannot disagree. Which names may stream at all is the spec's decision
(:meth:`flow.spec.ModelSpec.plan_streams`, format-agnostic); what actually streams is decided here,
against the budgets.
"""

from mlx.utils import tree_flatten

from flow.settings import Settings
from . import experts, partition, store


def sizes(spec) -> dict:
    """The size of each kind's streamable set, in bytes."""
    out: dict = {}
    for name, kind in spec.stream_kinds.items():
        out[kind] = out.get(kind, 0) + spec.tensors[name].nbytes
    return out


def minimum(spec, settings: dict) -> dict:
    """The floor per kind: the smallest set a call can route through, in bytes -- the store's own
    plan at a zero budget, which is one definition for a stack (a call's worth of slots), for a
    single-row table (an arena to stage the call in) and for the run guard."""
    out: dict = {}
    for kind in sorted({k for k in spec.stream_kinds.values()}):
        groups = store.groups_of(spec, sorted(n for n, k in spec.stream_kinds.items() if k == kind),
                                 kind)
        capacity = {g: (len(gspec["items"]), gspec["per_item"]) for g, gspec in groups.items()}
        p = store.plan(capacity, {g: 0 for g in groups},
                       store.floor_slots(spec.top_k(),
                                         int(settings.get("min_slots", Settings().min_slots))),
                       row_items=[g for g in groups if groups[g]["row_item"]])
        out[kind] = sum(slots * per for slots, per in p.values())
    return out


def budgets(spec, settings: dict) -> dict:
    """Each kind's budget, clamped: up to the floor, down to the size of the set, and a negative
    budget -- or a budget that covers the set -- is the whole set."""
    sizes_, floors, out = sizes(spec), minimum(spec, settings), {}
    for kind in sizes_:
        asked = int(float(settings.get(f"{kind}_cache_gb", 0)) * 1e9)
        out[kind] = sizes_[kind] if asked < 0 else max(floors[kind], min(asked, sizes_[kind]))
    return out


def streaming(spec, settings: dict) -> dict:
    """``{name: kind}`` for the tensors that will actually stream -- a kind whose budget covers its
    whole set is resident, and goes down the loader's ordinary path."""
    budgets_, sizes_ = budgets(spec, settings), sizes(spec)
    return {n: k for n, k in spec.stream_kinds.items() if budgets_[k] < sizes_[k]}


def caches(spec, settings: dict) -> dict:
    """What the caches cost, per kind -- the clamped budget, and nothing for a kind that ends up
    resident, because the resident set already counts it."""
    budgets_, streaming_ = budgets(spec, settings), streaming(spec, settings)
    return {kind: budgets_[kind] for kind in streaming_.values()}


def max_context(spec, settings: dict) -> int:
    """The largest context that fits: what the memory limit leaves for KV after the resident set
    and the caches, capped by the model's own limit. Floored to a multiple of 64 -- the KV block
    boundary -- so the cache never ends mid-block."""
    dtype = spec.kv_dtype(settings.get("kv_bits"))
    per_token = spec.kv_bytes_per_token(dtype, dtype)
    base = spec.resident_bytes + sum(caches(spec, settings).values()) + spec.kv_state_bytes()
    model_max = spec.max_context()
    limit = settings.get("memory_limit_gb")
    if limit:
        room = max(int((limit * 1e9 - base) / per_token), 0) // 64 * 64
        return min(room, model_max) if model_max else room
    return int(model_max or 0)


def context_size(spec, settings: dict) -> int:
    """The context this run uses: what was asked for, clamped to max_context; an unset ask takes
    the most that fits."""
    asked = settings.get("context_size")
    mx = max_context(spec, settings)
    return min(int(asked), mx) if asked else mx


def cost(spec, settings: dict) -> dict:
    """What loading this model would add: weights, the store's arenas, the KV at this model's
    context size and cache width. All of it config-derived -- nothing has to load to answer."""
    arenas = sum(caches(spec, settings).values())
    dtype = spec.kv_dtype(settings.get("kv_bits"))
    kv = spec.kv_bytes_per_token(dtype, dtype) * context_size(spec, settings) \
        + spec.kv_state_bytes()
    return {"weights": spec.resident_bytes, "arenas": arenas, "kv": kv,
            "total": spec.resident_bytes + arenas + kv}


def stats(store) -> dict:
    """One store's counters, spelled the same whatever kind it is: hits, misses, what it kept,
    and the two stalls -- wall time in SSD reads and in the D2H sync for routing ids."""
    s = dict(store.stats()) if hasattr(store, "stats") else {}
    return {"hits": s.get("hits", 0), "misses": s.get("misses", 0),
            "hit_percent": 100.0 * (s.get("hit_rate") or 0.0),
            "evictions": s.get("evictions", 0), "resolves": getattr(store, "resolves", 0),
            "bytes_read": getattr(store, "bytes_read", 0),
            "resident_bytes": s.get("resident_bytes", 0),
            "read_seconds": float(s.get("read_seconds") or 0.0),
            "host_seconds": float(s.get("host_seconds") or 0.0)}


def setup(model, spec, settings: dict, leaves=None) -> dict:
    """Put the streaming on the tree the loader built: ``{kind: store}``, empty when nothing streams.

    The spec's byte ranges are the whole contract -- nothing is loaded for the store, and nothing is
    copied. The experts go through mlx-vlm's own partition, patch and report (:mod:`flow.experts`);
    the n-gram table goes through the arena store directly, because mlx-vlm has no version of it, and
    its leaves answer through mlx-kquant's kernels.
    """
    if settings.get("no_stream"):
        return {}
    per, streaming_ = budgets(spec, settings), streaming(spec, settings)
    stores: dict = {}
    for kind in sorted({k for k in streaming_.values()}):
        names = sorted(n for n in streaming_ if streaming_[n] == kind)
        if kind == "expert":
            stores[kind] = experts.setup(model, spec, names, per[kind], settings, leaves)
        elif kind == "ngram" and leaves is not None:
            stores[kind] = ngram(model, spec, names, per[kind], settings, leaves)
    return stores


def ngram(model, spec, names: list, budget: int, settings: dict, leaves) -> object:
    """The n-gram table's arena: the store reads it a row at a time and the leaves it installs answer
    through the kernels their codec wants -- mlx-kquant's gather for a gguf codec, mlx's dequantize
    for an affine triple. The tree keeps the table split into shards so a lookup touches only the
    shards its indices fall in."""
    engine = store.build(spec, names, "ngram", budget, settings)
    leaves.install_ngram(model, shards_for(model, spec, names), engine)
    engine.wire()
    return engine


def shards_for(model, spec, names: list) -> dict:
    """What each tree leaf of the n-gram table streams: ``{leaf path: swap}``, the swap carrying the
    store group(s) the leaf answers through, its rows' dtype and shape, and the row offset it adds.
    Two shapes of file, one rule:

    * a **flat table** (gguf: one tensor, the store's group is its whole rows) -- every shard leaf
      owns a slice of the rows and is told where its slice starts;
    * **per-shard tensors** (mlx: ``<container>.shards.<j>.{weight,scales,biases}``) -- each shard
      is its own group, so the leaf's offset is zero and the scales/biases groups ride beside it
      when the codec keeps them outside the wire.

    The shards are found by shape -- ``<container>.shards.<j>.weight``, :mod:`flow.plan`'s rule --
    because the file's name for the table is not always the tree's path to it."""
    containers = partition.shards([p for p, _ in tree_flatten(model.leaf_modules())])
    assert containers, "the n-gram table streams, but the tree has no sharded embedding for it"
    params = dict(tree_flatten(model.parameters()))
    per_shard: dict = {}
    flat: list = []
    for name in names:
        ref = spec.tensors[name]
        m = partition.NGRAM_SHARD_RE.match(ref.target)
        if m:
            per_shard.setdefault(m["container"], {}).setdefault(int(m["j"]), {})[m["kind"]] = (
                store.group_of(ref.target)[0], ref)
        else:
            flat.append((store.group_of(ref.target)[0], ref))
    out: dict = {}
    for container, shards in per_shard.items():
        assert container in containers, f"{container}: the tree has no sharded embedding for it"
        leaves_of = containers[container]           # the leaves, in shard order
        for j, kinds in sorted(shards.items()):
            group, ref = kinds["weight"]
            out[leaves_of[j]] = {
                "group": group, "codec": ref.dtype, "shape": tuple(ref.shape), "offset": 0,
                "scales": kinds.get("scales", (None, None))[0],
                "biases": kinds.get("biases", (None, None))[0],
                "quant": _shard_quant(spec, ref.target)}
    for group, ref in flat:
        for tensors in containers.values():
            run = 0
            for tensor in tensors:
                shape = tuple(params[tensor].shape)
                out[tensor] = {"group": group, "codec": ref.dtype, "shape": shape, "offset": run,
                               "scales": None, "biases": None, "quant": None}
                run += shape[0]
            # the tree's shards may cover a prefix of the file's table: the file pads it past
            # what any head indexes, and the padding sits at the tail
            assert run <= ref.shape[0], (run, ref.shape[0])
    return out


def _shard_quant(spec, target: str) -> dict:
    """The shard's quantization, as the config spells it -- the per-path entry (under every spelling
    that names the shard, the way mlx-vlm resolves them), else the checkpoint's default."""
    quant = spec.config.get("quantization") or spec.config.get("quantization_config") or {}
    module = target[: -len(".weight")] if target.endswith(".weight") else target
    spellings = [module]
    if "model." in module:
        spellings.append(module[module.index("model."):])
    for key in dict.fromkeys(spellings):
        hit = quant.get(key)
        if hit:
            return {"group_size": int(hit["group_size"]), "bits": int(hit["bits"])}
    return {"group_size": int(quant.get("group_size", 64)), "bits": int(quant.get("bits", 4))}
