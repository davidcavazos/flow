"""The store: a byte-budgeted LRU of the tensors that will not fit, read straight off the file.

A *group* is the set of items one id addresses in one place: the stacked experts of one projection,
the per-expert tensors of one projection when the file names them one by one, the rows of a lookup
table. Each item is a byte range -- ``file, offset, nbytes`` -- and both file formats give byte
ranges, a GGUF from its tensor table and a checkpoint from its safetensors header, so one store
serves both and neither needs a repack. :func:`groups_of` is the one place that turns a spec into
groups, so neither format has to say anything about storage.

A group is ``{items: {id: (file, offset, nbytes)}, shape: per-item, itemsize: bytes per element,
dtype:, codec: "", row_item: bool, layer:, proj:, kind:, names: [the spec names it holds]}``.

One arena per group: ``mlx_kquant.arena_alloc`` hands back page-aligned host memory wrapped no-copy
in a Metal buffer, so the resident set *is* the arena and the engine's ids come back remapped to
slots. A hit is a slot number; a miss is one ``preadv`` of that item's byte range into the slot it
lands in.

The budget is split across the groups that share it and capped at each group's own item count -- a
group cannot hold more items than it has -- and the bytes the caps free go back to the groups that
can still use them, so a budget past the corpus allocates the corpus. :func:`plan` is one definition,
used by the plan and by the store, so the two cannot disagree about what a run costs.

A group whose item is a single row -- the n-gram table -- is the one that can run with no cache at
all: its lookups are a dozen ~90-byte rows a token, so those bytes are cheaper to re-read than to
keep, and its arena only stages a call. A group of stacked experts cannot do that: a call routes to
``top_k`` of them, so it needs slots to land in even on a zero budget.

Ids cross to the host once per layer, not once per leaf -- the engine hands the same indices array to
every projection of a layer, so the first caller's drain answers for the layer. Pin the arenas and put
them in mlx-kquant's residency set: an arena the kernel can reclaim is not a cache, and an arena the
GPU has to map per access costs the gather 3-4x past the box's headroom.

``num_experts``, ``experts_present``, ``get``, ``get_many``, ``get_all`` and ``stats`` are mlx-vlm's
``ExpertStore`` interface, spelled as mlx-vlm spells it: its ``patch_model`` and
``OffloadedSwitchGLU`` drive a store through those, and never ask where the bytes came from.
"""

import ctypes
import fcntl
import heapq
import math
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx_kquant as kq
from mlx_kquant.codec_geometry import CODEC_GEOMETRY
from mlx_vlm.moe_offload import PEREXPERT_RE, STACKED_FUSED_RE, STACKED_RE

from flow import log
from flow.settings import Settings
from flow.util import human_bytes
from . import partition
from .dtypes import ELEMENT_BYTES, MLX_DTYPE, bytes_per_row

# macOS's own cache knobs, the fcntl commands from <sys/fcntl.h>
F_RDAHEAD, F_NOCACHE = 45, 48
_LIBC = ctypes.CDLL(None)       # mlock lives here

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
KINDS = ("weight", "scales", "biases")

# how fast a cached expert's frequency decays, in resolves: long enough that an expert the model
# keeps routing to survives a scan of the id space, short enough that one used once does not stick
HALF_LIFE = 8
DECAY = 0.5 ** (1.0 / HALF_LIFE)


def arena_shape(ref) -> tuple:
    """One item's shape in an arena, in the units the kernels want it in: wire bytes for a codec,
    elements for a native dtype (which is then viewed back through :func:`arena_view`)."""
    return ref.shape[:-1] + (bytes_per_row(ref.dtype, ref.shape[-1]),) \
        if ref.dtype in CODEC_GEOMETRY else tuple(ref.shape)


def itemsize(ref) -> int:
    return 1 if ref.dtype in CODEC_GEOMETRY else ELEMENT_BYTES[ref.dtype]


def group_of(name: str) -> tuple:
    """``(group, item, layer, proj, kind)`` for one spec name, grouped the way mlx-vlm spells it: a
    name that names a single item reports the item; a name that names a whole group (a stack, a
    fused stack) reports ``None`` and its items are its own slices. A shard of the n-gram table is
    its own group of rows, keyed so the shard's weight/scales/biases resolve together. A name that
    is no expert tensor's -- a lookup table -- is its own group, and its items are its rows."""
    for regex in (PEREXPERT_RE, STACKED_FUSED_RE, STACKED_RE):
        m = regex.match(name)
        if m:
            group = f"layers.{int(m['layer'])}.{m['proj']}.{m['kind']}"
            j = m.groupdict().get("j")
            return group, (int(j) if j is not None else None), int(m["layer"]), m["proj"], m["kind"]
    m = partition.NGRAM_SHARD_RE.match(name)
    if m:
        # one row shard's tensor: its rows are the group's items, and the layer key ties the
        # shard's weight/scales/biases together so one lookup resolves all three
        return (f"ngram.{m['container']}.{m['j']}.{m['kind']}", None,
                f"ngram.{m['container']}.{m['j']}", None, m["kind"])
    return name, None, None, None, None


def bytes_per_item(spec, name, items) -> int:
    """Wire bytes per item -- the file states the whole range, and the items divide it."""
    return spec.tensors[name].nbytes // max(int(items), 1)


class _LRU:
    """Ids to slots, with **decayed-frequency** eviction.

    Not recency: expert routing is near-uniform and arrives in ascending id order, and a prefill
    chunk's expert list repeats across chunks -- so an LRU evicts every expert the next chunk is
    about to ask for. Measured on a repeated ascending stream: a 145-slot LRU serves 6% of the
    reads, frequency 47%, the whole 256-expert set 98%. The decay lets an expert used once go once
    its run of uses has aged past ``HALF_LIFE`` resolves."""

    def __init__(self, capacity: int):
        self.hot, self.free = OrderedDict(), list(range(capacity))
        self.score, self.used, self.clock = {}, {}, 0
        self.heap = []                   # (score, id), stale entries left for the pop to skip

    def _victim(self, asked) -> int:
        """The lowest-scoring id this call does not want. The heap makes it O(log n): a stale entry
        is one whose score has moved since it was pushed, and the current score is the check. An id
        this call wants goes back -- dropping it would leave it with no entry to be chosen by."""
        skipped = []
        while self.heap:
            score, victim = heapq.heappop(self.heap)
            if victim in self.hot and self.score.get(victim) == score:
                if victim not in asked:
                    for back in skipped:
                        heapq.heappush(self.heap, back)
                    return victim
                skipped.append((score, victim))   # wanted: put it back and look further
        # the heap can drain (every entry stale, or every live id wanted); fall back to a scan
        return min((e for e in self.hot if e not in asked), key=self.score.__getitem__)

    def resolve(self, want):
        """``(slots, misses, evicted)``: ``slots`` is ``{id: slot}`` for every id asked, ``misses``
        the ones not already held -- the caller reads those into the slots ``slots`` gives them."""
        self.clock += 1
        slots, misses, asked, evicted = {}, [], set(want), 0
        for e in want:
            if e in self.hot:
                self.score[e] = self.score[e] * DECAY ** (self.clock - self.used[e]) + 1.0
                self.used[e] = self.clock
                heapq.heappush(self.heap, (self.score[e], e))
                slots[e] = self.hot[e]
                continue
            if self.free:
                slot = self.free.pop(0)
            else:
                victim = self._victim(asked)
                slot = self.hot.pop(victim)            # the victim's slot is the room
                self.score.pop(victim)
                self.used.pop(victim)
                evicted += 1
            self.hot[e] = slot
            self.score[e], self.used[e] = 1.0, self.clock
            heapq.heappush(self.heap, (1.0, e))
            slots[e] = slot
            misses.append(e)
        return slots, misses, evicted


class Rows:
    """A lazy ``{id: (file, offset, nbytes)}`` for a table too big to enumerate: the n-gram table
    holds hundreds of millions of rows, and a dict of them would cost more than the table itself.
    The same interface the dict serves, computed from one byte range."""

    def __init__(self, file: str, offset: int, per: int, count: int):
        self.file, self.offset, self.per, self.count = file, offset, per, int(count)
        self.files = {file}

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> tuple:
        return self.file, self.offset + i * self.per, self.per

    def __iter__(self):
        return iter(range(self.count))

    def __contains__(self, i: int) -> bool:
        return 0 <= i < self.count


def groups_of(spec, names, kind: str) -> dict:
    """``{group: spec}`` -- the spec's byte ranges gathered into the groups one store serves. A name
    that names a whole group (a stack, a table) is its own group and splits along axis 0; a name
    that names a single item joins the group its own name spells. ``row_item`` marks the groups whose
    item is one row, the only ones that can run uncached.

    ``spec`` is the canonical :class:`flow.spec.ModelSpec`, so this is the whole of what the store
    needs from either format: every item is a byte range and nothing is copied or repacked."""
    out: dict = {}
    for name in names:
        ref = spec.tensors[name]
        group, j, layer, proj, k = group_of(ref.target)
        shape = arena_shape(ref)[1:] if j is None else arena_shape(ref)
        g = out.setdefault(group, {"items": {}, "shape": list(shape),
                                   "codec": ref.dtype if ref.dtype in CODEC_GEOMETRY else "",
                                   "dtype": ref.dtype, "itemsize": itemsize(ref),
                                   "row_item": kind == "ngram",
                                   "layer": layer, "proj": proj, "kind": k, "names": []})
        g["names"].append(name)
        if j is not None:                                       # one tensor, one item
            g["items"][j] = (ref.file, ref.offset, ref.nbytes)
        elif g["row_item"]:                                     # a table of millions of rows: lazy
            g["items"] = Rows(ref.file, ref.offset,
                              bytes_per_item(spec, name, ref.shape[0]), ref.shape[0])
        else:
            per = bytes_per_item(spec, name, ref.shape[0])       # the stack's own slices
            for i in range(ref.shape[0]):
                g["items"][i] = (ref.file, ref.offset + i * per, per)
    for g in out.values():
        g["per_item"] = math.prod(g["shape"]) * g["itemsize"]
    return out


def plan(capacity: dict, budgets: dict, min_slots: int = 16, stream_rows: int = 8192,
         row_items=()) -> dict:
    """``{group: (slots, bytes per item)}`` -- what a run costs, from the file alone, one definition
    for the plan and the store. ``capacity`` is ``{group: (items, bytes per item)}`` and
    ``min_slots`` is the floor the caller sets (a stacked group needs it even on a zero budget, so a
    caller passes it already raised to two calls' worth). A group of single-row items with no budget
    stages the call instead of caching it, so it gets the staging arena rather than nothing."""
    slots = allocate_slots(capacity, budgets, min_slots)
    return {g: (max(slots[g], stream_rows if not budgets[g] and g in row_items else 0),
                capacity[g][1]) for g in capacity}


def allocate_slots(capacity: dict, budgets: dict, min_slots: int = 16) -> dict:
    """Slots per group: split each budget across its groups, cap a group at its own item count, and
    give the bytes the caps free back to the groups that can still use them."""
    out, groups = {}, {}
    for group, budget in budgets.items():
        groups.setdefault(budget, []).append(group)
    for budget, group in sorted(groups.items()):
        live, left = list(group), float(budget)
        while live:
            share = left / len(live)
            capped = [g for g in live if share >= capacity[g][0] * capacity[g][1]]
            if not capped:
                for g in live:
                    out[g] = max(min_slots, int(share // capacity[g][1]))
                break
            for g in capped:
                left -= capacity[g][0] * capacity[g][1]
                out[g] = capacity[g][0]
                live.remove(g)
    return out


def floor_slots(top_k: int, min_slots: int = 16) -> int:
    """The floor per group: a call routes ``top_k`` of them, so it needs slots to land the routings
    in even on a zero budget. One definition, for the store, the plan and the guard."""
    return max(int(min_slots), 2 * int(top_k))


def build(spec, names: list, kind: str, budget: int, settings: dict) -> "Store":
    """One store, one budget: the groups the spec's byte ranges make, at the budget the caller gave
    this kind. The clamp already happened (in :mod:`flow.runtime.stream`), so what it says is what it gets."""
    groups = groups_of(spec, names, kind)
    return Store(groups, {g: budget for g in groups}, spec.top_k(),
                 min_slots=int(settings.get("min_slots", Settings().min_slots)),
                 threads=int(settings.get("threads", Settings().threads)),
                 cache=bool(settings.get("store_cache", Settings().store_cache)),
                 readahead=bool(settings.get("store_readahead", Settings().store_readahead)),
                 coalesce=bool(settings.get("coalesce_reads")),
                 read_ahead=int(settings.get("prefill_read_ahead", Settings().prefill_read_ahead)))


class Store:
    """The groups, the budget they share, and the ids they answer.

    ``groups`` is ``{name: {"items": {id: (file, offset, nbytes)}, "per_item": bytes, "shape": [...],
    "codec": str, "row_item": bool}}``, ``budgets`` is ``{name: bytes}`` -- one budget shared by the
    groups of one kind, which :func:`allocate_slots` splits.
    """

    def __init__(self, groups: dict, budgets: dict, top_k: int, min_slots: int = 16,
                 stream_rows: int = 8192, threads: int = 8, cache: bool = True,
                 readahead: bool = False, layer_resolve: bool = True, pin: bool = True,
                 residency: bool = True, coalesce: bool = False, read_ahead: int = 2):
        self.groups, self.budgets, self.top_k = groups, budgets, int(top_k)
        self.coalesce = bool(coalesce)
        # expert reads kept in flight during prefill (the wide-batch pipeline's depth); 0 = synchronous
        self.read_ahead = max(0, int(read_ahead))
        assert groups, "a store with no groups has nothing to stream"
        files = set()
        for spec in groups.values():
            items = spec["items"]
            files |= items.files if isinstance(items, Rows) else {t[0] for t in items.values()}
        self.fds = {f: os.open(f, os.O_RDONLY) for f in files}
        self.min_slots = floor_slots(self.top_k, min_slots)
        self.threads, self.layer_resolve = max(1, int(threads)), layer_resolve
        self.pin, self.residency = bool(pin), bool(residency)
        self.row_items = {g for g in groups if groups[g]["row_item"]}
        self.ids_memo = None            # (array, ids): mlx-vlm hands the same array to a layer
        # File-cache policy for the streamed reads. The mlock'd, residency-set arena is the
        # primary cache; these two fcntl flags tune the OS page cache (UBC) and readahead.
        for fd in self.fds.values():
            fcntl.fcntl(fd, F_NOCACHE, 0 if cache else 1)
            fcntl.fcntl(fd, F_RDAHEAD, 1 if readahead else 0)
        self.pool = ThreadPoolExecutor(max_workers=self.threads) if self.threads > 1 else None
        # a layer's projections route the same experts, so one resolve fills the layer's arenas
        self.layer = {g: [g] + [o for o in groups if o != g and groups[o]["layer"] == groups[g]["layer"]]
                      for g in groups}
        # mlx-vlm's layout: one layer's groups, by projection and kind
        self.by_layer = {}
        for g, spec in groups.items():
            self.by_layer.setdefault(spec["layer"], {})[(spec["proj"], spec["kind"])] = g
        self.arenas, self.caches = {}, {}
        # prefill staging: small ping-pong buffers the wide-batch path reads experts into and the
        # gather kernel reads from, so a fit's read overlaps the previous fit's compute. Shared by
        # shape/codec/slot count -- layers run in sequence, so one buffer pair serves them all.
        self._staging = {}
        self.consumers = []            # leaves that cache an arena and must be refreshed on resize
        self.hit = self.miss = self.bytes_read = self.resolves = self.evictions = 0
        self.shrinks = self.shrink_bytes = 0
        self.shrink_seconds = 0.0
        # host drains (one per layer resolve), fits the arena could not hold, the bytes read
        # through staging, and the widest expert set one call asked for -- the four that say *why*
        # a phase stalled, not just how long
        self.syncs = self.fits = self.staged_bytes = self.peak_set = 0
        # wall time in the two phases that stop the model: the SSD reads, and the D2H sync that
        # drains the GPU queue to bring a layer's routing ids to the host. Both are stalls --
        # nothing computes while they run -- and the split between them is what localizes a
        # streaming bottleneck (reads: the cache is too small or the disk is slow; host: the
        # per-layer sync floor, which no budget touches).
        self.read_seconds = self.host_seconds = 0.0
        self.stream_rows = stream_rows
        self._apply_budget(budgets, prefill=True)

    def _apply_budget(self, budgets: dict, prefill: bool) -> None:
        """(Re)compute the slot plan for ``budgets`` and allocate one arena per group. ``prefill``
        fills a group whose arena is the size of the whole set once -- the load-time full-residency
        fast path; a shrink allocates fresh and empty, and the cache warms as the run goes on."""
        self.budgets = budgets
        capacity = {g: (len(spec["items"]), spec["per_item"]) for g, spec in self.groups.items()}
        self.plan = plan(capacity, budgets, self.min_slots, self.stream_rows, self.row_items)
        self.slots = {g: p[0] for g, p in self.plan.items()}
        # the groups that stage a call instead of caching: a single-row item and no budget
        self.stream = {g: self.slots[g] for g in self.groups
                       if not budgets[g] and self.groups[g]["row_item"]}
        for group, spec in self.groups.items():
            n = self.plan[group][0]
            arr, view = kq.arena_alloc([n] + list(spec["shape"]), spec["itemsize"])
            if spec["itemsize"] > 1 and spec["dtype"] in MLX_DTYPE:
                # a native float dtype: the arena is bytes until viewed; an integer one (mlx's
                # packed weights are u32) is already what the kernel wants
                arr = arr.view(MLX_DTYPE[spec["dtype"]])
            self.arenas[group] = (arr, view)
            if self.pin and view.nbytes:
                self.pin_arena(view)
            if self.residency and view.nbytes:
                kq.residency_insert(arr)
            self.caches[group] = _LRU(n)
            if prefill and n and n >= len(spec["items"]) > 1:
                # an arena the size of the group is filled once (a one-item group has nothing to
                # skip: the ordinary path fills it on the first call)
                self.read_many([(group, i, i) for i in sorted(spec["items"])])
                self.caches[group] = _LRU(n)
                self.caches[group].free = list(range(len(spec["items"]), n))
                for i in sorted(spec["items"]):
                    self.caches[group].hot[i] = i
        if self.residency:
            self.wire()

    def add_consumer(self, consumer) -> None:
        """A leaf that caches one of this store's arenas; it is refreshed on :meth:`resize`."""
        self.consumers.append(consumer)

    def unpin_arena(self, view) -> None:
        """munlock one arena -- the inverse of :meth:`pin_arena`."""
        import numpy as np
        base = np.frombuffer(view, dtype=np.uint8).ctypes.data
        _LIBC.munlock(ctypes.c_void_p(base), ctypes.c_size_t(view.nbytes))

    def _free_arenas(self) -> int:
        """Release every arena -- erase it from the residency set, unpin it, drop it -- and return
        the bytes freed. The sync first: no GPU work may still be reading the buffers."""
        mx.synchronize()
        freed = 0
        for group, arena in self.arenas.items():
            arr, view = arena
            if arr is None:
                continue
            if self.residency and view.nbytes:
                kq.residency_erase(arr)
            if self.pin and view.nbytes:
                self.unpin_arena(view)
            freed += view.nbytes
        self.arenas.clear()
        self.caches.clear()
        # the staging buffers are keyed by the slot count, so a resize orphans every one of them:
        # pinned and in the residency set, and nothing reads them again
        for _arr, view in self._staging.values():
            if self.residency and view.nbytes:
                kq.residency_erase(_arr)
            if self.pin and view.nbytes:
                self.unpin_arena(view)
        self._staging.clear()
        self.ids_memo = None
        import gc
        gc.collect()
        return freed

    def resize(self, new_budget: int) -> None:
        """Move the cache to ``new_budget``: free every arena, then allocate fresh and empty. The
        experts are not copied -- the cache warms as the run goes on, which is cheap when shrinks
        are infrequent (the pool block). The leaves that read the arenas are refreshed to the new
        buffers. Counted for the shrink metrics and logged."""
        t0 = time.perf_counter()
        before = self.resident_bytes()
        self._free_arenas()
        self._apply_budget({g: new_budget for g in self.groups}, prefill=False)
        for consumer in self.consumers:
            consumer.refresh()
        self.shrinks += 1
        self.shrink_bytes += before - self.resident_bytes()
        self.shrink_seconds += time.perf_counter() - t0
        log.info(log.line("cache", f"expert cache resized {human_bytes(before)} -> "
                                   f"{human_bytes(self.resident_bytes())}, empty, warming"))

    def wire(self) -> bool:
        """Commit the residency set once, after every arena is inserted."""
        return bool(self.residency and any(a[0] is not None for a in self.arenas.values())) \
            and bool(kq.residency_commit())

    def pin_arena(self, view) -> None:
        """mlock one arena: the reader's writes and the GPU's reads stop paying a fault per page.
        A pinned arena cannot be reclaimed, and an unpinned one costs the gather 20 faults a read."""
        import numpy as np       # load-time only; the address comes back off the buffer itself
        base = np.frombuffer(view, dtype=np.uint8).ctypes.data
        _LIBC.mlock(ctypes.c_void_p(base), ctypes.c_size_t(view.nbytes))

    # ---------------------------------------------------------------- ids and slots (the leaf's side)

    def host_ids(self, indices) -> list:
        """This call's ids on the host -- the first caller's drain answers for the layer."""
        if self.ids_memo is not None and self.ids_memo[0] is indices:
            return self.ids_memo[1]
        t0 = time.perf_counter()
        ids = mx.array(indices).reshape(-1).tolist()
        self.host_seconds += time.perf_counter() - t0
        self.syncs += 1
        self.ids_memo = (indices, ids)
        return ids

    def slots_for(self, group, ids) -> list:
        """Engine ids -> arena slots, in the order asked. Whole-call, so eviction can skip what this
        call is about to use, and distinct, because a call routes to the same hot expert from several
        rows all the time."""
        ids = [int(i) for i in (ids.tolist() if hasattr(ids, "tolist") else ids)]
        want = ids
        self.resolves += 1
        if group in self.stream:                    # no cache: every lookup is a read
            assert len(want) <= self.stream[group], f"{group}: {len(want)} rows in a staged arena"
            self.miss += len(want)
            self.read_many([(group, e, i) for i, e in enumerate(want)])
            return list(range(len(want)))           # slot == position in the call
        want = list(dict.fromkeys(want))
        self.peak_set = max(self.peak_set, len(want))
        group_ = self.layer[group] if self.layer_resolve else [group]
        if len(want) > min(self.slots[g] for g in group_):
            group_ = [group]        # a set one arena fits can overflow a sibling's smaller one
        self.read_many([job for g in group_ for job in self.reserve(g, want)])
        return [self.caches[group].hot[i] for i in ids]

    def reserve(self, group, want) -> list:
        """One group's pass over a call's distinct ids: hits are counted, misses get a slot and come
        back as read jobs. See :class:`_LRU` for the eviction rule."""
        cache = self.caches[group]
        assert len(want) <= len(cache.hot) + len(cache.free), \
            f"{group}: {len(want)} distinct in a {len(cache.hot) + len(cache.free)}-slot arena"
        slots, misses, evicted = cache.resolve(want)
        self.hit += len(want) - len(misses)
        self.miss += len(misses)
        self.evictions += evicted
        return [(group, e, slots[e]) for e in misses]

    def read_many(self, jobs) -> None:
        """A call's misses, read concurrently -- lanes are the only queue depth there is (macOS has no
        io_uring; pread releases the GIL, so threads are the lanes). With ``coalesce``, runs of
        contiguous file ranges merge into one preadv each: a prefill chunk misses most of a stacked
        tensor, and its experts sit next to each other in the file, so the sweep becomes a handful
        of large sequential reads instead of thousands of small ones."""
        if not jobs:
            return
        t0 = time.perf_counter()
        try:
            if self.coalesce:
                self._read_coalesced(jobs)
                return
            if self.pool is None or len(jobs) == 1:
                for job in jobs:
                    self.read(*job)
                return
            list(self.pool.map(lambda job: self.read(*job), jobs))
        finally:
            self.read_seconds += time.perf_counter() - t0

    # one preadv carries at most this many segments on macOS
    IOV_MAX = 1024

    def _coalesce(self, jobs) -> list:
        """``[(file, offset, [buf])]``: jobs sorted by file offset, adjacent ranges merged into one
        run. Each buf is the arena slot the item lands in -- a preadv's segments may sit anywhere
        in memory, so the scatter costs nothing."""
        by_file = {}
        for group, item, slot in jobs:
            f, offset, nbytes = self.groups[group]["items"][item]
            view = self.arenas[group][1]
            by_file.setdefault(f, []).append((offset, nbytes, view[slot * nbytes:(slot + 1) * nbytes]))
        runs = []
        for f, lst in by_file.items():
            lst.sort(key=lambda x: x[0])
            start = off = None
            bufs = []
            for offset, nbytes, buf in lst:
                if off is not None and offset == off:   # adjacent: same run
                    off += nbytes
                    bufs.append(buf)
                else:
                    if bufs:
                        runs.append((f, start, off, bufs))
                    start, off, bufs = offset, offset + nbytes, [buf]
            if bufs:
                runs.append((f, start, off, bufs))
        return runs

    def _read_coalesced(self, jobs) -> None:
        units = []
        for f, start, _end, bufs in self._coalesce(jobs):
            offset, i = start, 0
            while i < len(bufs):
                chunk = bufs[i:i + self.IOV_MAX]
                units.append((f, offset, chunk))
                offset += sum(len(b) for b in chunk)
                i += self.IOV_MAX
        if self.pool is None or len(units) == 1:
            for f, offset, bufs in units:
                self._pread(f, offset, bufs)
            return
        list(self.pool.map(lambda u: self._pread(*u), units))

    def _pread(self, f, offset, bufs) -> None:
        got = os.preadv(self.fds[f], bufs, offset)
        assert got == sum(len(b) for b in bufs), (f, offset, got)
        self.bytes_read += got

    def read(self, group, item, slot) -> None:
        """One item's byte range, off the file, into the slot that holds it."""
        f, offset, nbytes = self.groups[group]["items"][item]
        view = self.arenas[group][1]
        got = os.preadv(self.fds[f], [view[slot * nbytes:(slot + 1) * nbytes]], offset)
        assert got == nbytes, (group, item, got, nbytes)
        self.bytes_read += got

    # ---------------------------------------------------------------- prefill staging

    def staging(self, group, parity):
        """One fit's worth of this group's wire bytes, in the rotating buffer chosen by ``parity``
        (the wide-batch pipeline keeps ``ahead`` reads in flight, so it cycles ``ahead + 1`` of
        these). Groups that share shape, codec and slot count share the buffer -- layers run in
        sequence and each fit is waited on before its buffer is reused. Pinned and in the residency
        set like the arenas, or the gather pays a map per access."""
        spec = self.groups[group]
        spec = self.groups[group]
        key = (tuple(spec["shape"]), spec["itemsize"], spec["codec"],
               self.slots[group], parity)
        buf = self._staging.get(key)
        if buf is None:
            arr, view = kq.arena_alloc([self.slots[group]] + list(spec["shape"]),
                                       spec["itemsize"])
            if spec["itemsize"] > 1 and spec["dtype"] in MLX_DTYPE:
                arr = arr.view(MLX_DTYPE[spec["dtype"]])
            if self.pin and view.nbytes:
                self.pin_arena(view)
            if self.residency and view.nbytes:
                kq.residency_insert(arr)
                kq.residency_commit()
            buf = (arr, view)
            self._staging[key] = buf
        return buf

    def read_staging(self, group, experts, parity):
        """Resolve ``experts`` into this parity's staging buffer, reading only the ones the arena
        does not already hold. Returns ``(slots, futures)`` -- ``slots[e]`` is where expert ``e``
        landed, which is what the gather's ``rhs_indices`` address -- and ``None`` for the futures
        when there is nothing to read.

        A resident expert is **copied** out of the arena into its staging slot, not re-read: the
        arena is what decode filled, and a copy is RAM against an SSD read. The slot layout is
        unchanged -- expert ``k`` lands at slot ``k`` -- so the gather and its ``rhs_indices`` do
        not know the difference.

        The staging buffer stays a scratch pad, not a cache: groups that share a shape share the
        buffer, so one cache across them is split between working sets that evict each other, and
        one cache per group costs a buffer per group, which the 16-slot floor makes unaffordable.
        The arena is the cache; this only declines to re-read what it holds."""
        _, view = self.staging(group, parity)
        nbytes = self.groups[group]["per_item"]
        self.staged_bytes += nbytes * len(experts)
        self.peak_set = max(self.peak_set, len(set(experts)))
        cache, (_, arena) = self.caches.get(group), self.arenas[group]
        held = cache.hot if cache is not None else {}
        by_file = {}
        for pos, e in enumerate(experts):
            slot = held.get(e)
            if slot is not None:                 # resident: copy it, do not read it
                view[pos * nbytes:(pos + 1) * nbytes] = \
                    arena[slot * nbytes:(slot + 1) * nbytes]
                self.hit += 1
                continue
            self.miss += 1
            f, offset, _ = self.groups[group]["items"][e]
            by_file.setdefault(f, []).append((offset, view[pos * nbytes:(pos + 1) * nbytes]))
        units = []
        for f, lst in by_file.items():
            lst.sort(key=lambda x: x[0])
            start = off = None
            bufs = []
            for offset, buf in lst:
                nb = len(buf)
                if off is not None and offset == off:
                    off += nb
                    bufs.append(buf)
                else:
                    if bufs:
                        units.append((f, start, bufs))
                    start, off, bufs = offset, offset + nb, [buf]
            if bufs:
                units.append((f, start, bufs))
        chunks = []
        for f, start, bufs in units:
            o, i = start, 0
            while i < len(bufs):
                chunk = bufs[i:i + self.IOV_MAX]
                chunks.append((f, o, chunk))
                o += sum(len(b) for b in chunk)
                i += self.IOV_MAX
        if not chunks:
            return None
        if self.pool is None:
            t0 = time.perf_counter()
            for f, o, bufs in chunks:
                self._pread(f, o, bufs)
            self.read_seconds += time.perf_counter() - t0
            return None
        return [self.pool.submit(self._pread, f, o, bufs) for f, o, bufs in chunks]

    def staging_wait(self, futs) -> None:
        """Block until a :meth:`read_staging`'s reads land -- the stall the pipeline could not hide,
        which is what ``read_seconds`` should charge for the overlapped reads."""
        if not futs:
            return
        t0 = time.perf_counter()
        for f in futs:
            f.result()
        self.read_seconds += time.perf_counter() - t0

    def row(self, group, item) -> mx.array:
        """One item's arena row -- what the kernels consume."""
        return self.arenas[group][0][self.caches[group].hot[item]]

    def global_scale(self, layer_id, j, projection):
        """NVFP4's per-expert global scale, in mlx-vlm's ``(scale, divide)`` shape. flow's stores
        serve none: a gguf codec keeps its scales inside the wire bytes, and mlx's affine has
        none -- so there is nothing to return, and mlx-vlm's per-path resolution sees that."""
        return (None, False)

    def codec(self, group) -> str:
        return self.groups[group]["codec"]

    def resident_bytes(self) -> int:
        """What the arenas hold -- the same arithmetic the plan uses, so the two cannot disagree."""
        return sum(slots * per for slots, per in self.plan.values())

    def cached_bytes(self) -> int:
        """What the arenas actually hold, as experts -- not what they are allocated to hold. The
        wide path copies a resident expert instead of re-reading it, so this is what dropping the
        cache costs a prefill: nothing on a cold cache, which is the first turn of a session."""
        return sum(len(cache.hot) * self.groups[g]["per_item"]
                   for g, cache in self.caches.items())

    @property
    def budget(self) -> int:
        """The cache's current total budget -- every group holds the same number, which
        :func:`allocate_slots` splits across them."""
        return next(iter(self.budgets.values())) if self.budgets else 0

    # ---------------------------------------------------------------- mlx-vlm's interface

    @property
    def num_experts(self) -> int:
        """Experts in a layer: the item count of the groups that hold a whole layer's experts."""
        return max([len(spec["items"]) for spec in self.groups.values()
                    if not spec["row_item"]] or [0])

    @property
    def _maps(self) -> dict:
        """mlx-vlm's own name for the layers this store answers, so its ``patch_model`` check works."""
        return self.by_layer

    def experts_present(self, layer_id) -> bool:
        return layer_id in self.by_layer

    def get(self, layer_id, j) -> tuple:
        """(gate, up, down), each (weight, scales, biases) -- mlx-vlm's layout, one expert.
        ``scales`` is mlx-kquant's placeholder when the codec keeps its scales inside the wire bytes,
        and the arena row when the file keeps them beside it."""
        return self.get_many(layer_id, [j])[j]

    def get_many(self, layer_id, needed) -> dict:
        """A routed set, resolved in one pass so the layer's arenas fill once."""
        return self.resolve(layer_id, [int(j) for j in needed])

    def get_all(self, layer_id, needed) -> dict:
        # mlx-vlm's bulk path. Its own version re-reads the layer's file and skips the LRU; here the
        # arenas *are* the residency set, so it is the same pass, just asked for more at once.
        return self.resolve(layer_id, [int(j) for j in needed])

    def resolve(self, layer_id, needed) -> dict:
        """One layer's experts in mlx-vlm's layout: ids to slots once, then the arena rows. A group
        the file has no bytes for -- a codec that keeps its scales inside the wire, a switch layer
        with no biases -- answers None, which is what mlx-vlm expects to see."""
        groups = self.by_layer.get(layer_id, {})
        for group in groups.values():
            self.slots_for(group, needed)
        return {j: tuple(tuple(self.row(groups[(proj, kind)], j) if (proj, kind) in groups else None
                               for kind in KINDS)
                          for proj in PROJECTIONS)
                for j in needed}

    def names(self) -> list:
        """Every spec name behind the groups -- mlx-vlm's ``plan`` input, so its partition and the
        store's cannot disagree about what a run streams."""
        return sorted(n for spec in self.groups.values() for n in spec["names"])

    def stats(self) -> dict:
        """mlx-vlm's own shape, so one report serves every store."""
        total = self.hit + self.miss
        return {"budget_bytes": sum(self.budgets.values()), "resident_bytes": self.resident_bytes(),
                "resident_experts": sum(len(c.hot) for c in self.caches.values()),
                "num_experts": self.num_experts,
                "num_layers": len(self.by_layer),
                "hits": self.hit, "misses": self.miss, "evictions": self.evictions,
                "hit_rate": (self.hit / total) if total else None,
                "resolves": self.resolves, "bytes_read": self.bytes_read,
                "read_seconds": self.read_seconds, "host_seconds": self.host_seconds,
                "shrinks": self.shrinks, "shrink_bytes": self.shrink_bytes,
                "shrink_seconds": self.shrink_seconds,
                "syncs": self.syncs, "fits": self.fits, "staged_bytes": self.staged_bytes,
                "peak_set": self.peak_set,
                "arena_slots": min(self.slots.values()) if self.slots else 0,
                "arena_items": max((len(sp["items"]) for sp in self.groups.values()), default=0)}


