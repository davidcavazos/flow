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
four cannot disagree. Which names may stream at all is decided here too (:func:`kinds`), against the
architecture's table -- a format supplies the table, not the rule.
"""

from mlx.utils import tree_flatten
from mlx_kquant.codec_geometry import CODEC_GEOMETRY

from flow.settings import Settings
from . import experts, partition, store


def kinds(spec, table: dict) -> dict:
    """``{name: kind}`` for the tensors a model may stream: the architecture's table -- ``{name
    suffix: kind}`` -- matched against the file's own names. Only a codec tensor can live in a store:
    the store hands the gather kernels the file's own bytes."""
    return {n: next(k for s, k in table.items() if n.endswith(s))
            for n, r in spec.tensors.items()
            if any(n.endswith(suffix) for suffix in table) and r.dtype in CODEC_GEOMETRY}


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


def cost(spec, settings: dict) -> dict:
    """What loading this model would add: weights, the store's arenas, the KV at this model's
    context size and cache width. All of it config-derived -- nothing has to load to answer."""
    arenas = sum(caches(spec, settings).values())
    dtype = spec.kv_dtype(settings.get("kv_bits"))
    kv = spec.kv_bytes_per_token(dtype, dtype) * int(settings.get("ctx_size", 0)) \
        + spec.kv_state_bytes()
    return {"weights": spec.resident_bytes, "arenas": arenas, "kv": kv,
            "total": spec.resident_bytes + arenas + kv}


def stats(store) -> dict:
    """One store's counters, spelled the same whatever kind it is: hits, misses, what it kept."""
    s = dict(store.stats()) if hasattr(store, "stats") else {}
    return {"hits": s.get("hits", 0), "misses": s.get("misses", 0),
            "hit_percent": 100.0 * (s.get("hit_rate") or 0.0),
            "evictions": s.get("evictions", 0), "resolves": getattr(store, "resolves", 0),
            "bytes_read": getattr(store, "bytes_read", 0),
            "resident_bytes": s.get("resident_bytes", 0)}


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
    through mlx-kquant's kernels. The tree keeps the table split into shards so a lookup touches only
    the shards its indices fall in, so each leaf is told where its slice of the rows starts before the
    store is built."""
    engine = store.build(spec, names, "ngram", budget, settings)
    leaves.install(model, shards_for(model, spec, names), engine)
    engine.wire()
    return engine


def shards_for(model, spec, names: list) -> dict:
    """One tensor, many leaves: each shard leaf owns a slice of the whole tensor's rows, so it is told
    where its slice starts and the store keeps the whole tensor's byte ranges. The shards are found
    by shape -- ``<container>.shards.<j>.weight``, :mod:`flow.plan`'s rule -- because the file's
    name for the table is not the tree's path to it."""
    containers = partition.shards([p for p, _ in tree_flatten(model.leaf_modules())])
    assert containers, "the n-gram table streams, but the tree has no sharded embedding for it"
    params = dict(tree_flatten(model.parameters()))
    out: dict = {}
    for name in names:
        ref = spec.tensors[name]
        group = store.group_of(ref.target)[0]      # the key the store's arenas answer under
        for tensors in containers.values():
            run = 0
            for tensor in tensors:
                shape = tuple(params[tensor].shape)
                out[tensor] = (group, ref.dtype, shape, run)
                run += shape[0]
            # the tree's shards may cover a prefix of the file's table: the file pads it past
            # what any head indexes, and the padding sits at the tail
            assert run <= ref.shape[0], (run, ref.shape[0])
    return out
