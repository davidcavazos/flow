"""The store: a byte-budgeted LRU of the tensors that will not fit, read straight off the file.

One arena per streamed tensor: ``mlx_kquant.arena_alloc`` hands back page-aligned host memory
wrapped no-copy in a Metal buffer, so the resident set *is* the arena and the engine's expert ids
come back remapped to slots. A hit is a slot number; a miss is one ``preadv`` of that row's byte
range into the slot it lands in. GGUF stacks its experts, so one expert is one contiguous range and
no repack is needed.

The budget is split across the tensors that share it and capped at each tensor's own table -- a
tensor cannot hold more slices than it has -- and the bytes the caps free go back to the tensors that
can still use them, so a budget past the corpus allocates the corpus. :func:`allocate_slots` is one
definition, used by the plan and by the store, so the two cannot disagree about what a run costs.

A tensor whose slice is a single row -- the n-gram table -- is the one that can run with no cache at
all: its lookups are a dozen ~90-byte rows a token, so those bytes are cheaper to re-read than to
keep, and its arena only stages a call. A stacked expert cannot do that: a call routes to ``top_k``
of them, so it needs slots to land in even on a zero budget.

Ids cross to the host once per layer, not once per leaf -- the engine hands the same indices array to
every projection of a layer, so the first caller's drain answers for the layer. Pin the arenas and
put them in mlx-kquant's residency set: an arena the kernel can reclaim is not a cache, and an arena
the GPU has to map per access costs the gather 3-4x past the box's headroom.
"""

import ctypes
import fcntl
import math
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx_kquant as kq

from .ops import bytes_per_row, bytes_per_slot

# macOS's own cache knobs, the fcntl commands from <sys/fcntl.h>
F_RDAHEAD, F_NOCACHE = 45, 48
_LIBC = ctypes.CDLL(None)       # mlock lives here


def allocate_slots(capacity: dict, budgets: dict, min_slots: int = 16) -> dict:
    """Slots per streamed tensor. ``capacity`` is ``{name: (slices, bytes per slice)}`` and
    ``budgets`` is ``{name: bytes}``; a tensor with no budget gets no arena at all (every lookup
    reads the file), except one whose slice is a stack, which gets the floor because a call has to
    land its routings somewhere."""
    out, groups = {}, {}
    for name, budget in budgets.items():
        groups.setdefault(budget, []).append(name)
    for budget, group in sorted(groups.items()):
        live, left = list(group), float(budget)
        while live:
            share = left / len(live)
            capped = [n for n in live if share >= capacity[n][0] * capacity[n][1]]
            if not capped:
                for n in live:
                    out[n] = max(min_slots, int(share // capacity[n][1]))
                break
            for n in capped:
                left -= capacity[n][0] * capacity[n][1]
                out[n] = capacity[n][0]
                live.remove(n)
    return out


def floor_slots(top_k: int, min_slots: int = 16) -> int:
    """The floor per streamed tensor: a call routes ``top_k`` of them, so it needs slots to land the
    routings in even on a zero budget. One definition, for the store, the plan and the guard."""
    return max(int(min_slots), 2 * int(top_k))


def minimum(refs: dict, top_k: int, min_slots: int = 16) -> dict:
    """The plan at a zero budget: every streamed tensor at its floor, which is the least a run can
    ask for -- the number ``flow inspect`` reports. The guard uses :func:`plan` at whatever the
    caller asked for; a request under the floor is clamped up to this."""
    return plan(refs, {n: 0 for n in refs}, floor_slots(top_k, min_slots))


def plan(refs: dict, budgets: dict, min_slots: int = 16, stream_rows: int = 8192) -> dict:
    """``{name: (slots, bytes per slot)}`` -- what a run costs, from the file alone, one definition
    for the plan and the store. ``min_slots`` is the floor the caller sets: a stacked tensor needs it
    even on a zero budget, so a caller passes its floor already raised to two calls' worth."""
    slots = allocate_slots({n: (r.shape[0], bytes_per_slot(r.dtype, r.shape))
                            for n, r in refs.items()}, budgets, min_slots)
    return {n: (max(slots[n], stream_rows if not budgets[n]
                    and math.prod(refs[n].shape[1:-1]) == 1 else 0),
                bytes_per_slot(refs[n].dtype, refs[n].shape)) for n in refs}


class Store:
    """``{name: TensorRef}`` for the tensors that will not fit, plus the budget they share."""

    def __init__(self, tensors: dict, top_k: int, budgets: dict, min_slots: int = 16,
                 stream_rows: int = 8192, threads: int = 8, nocache: bool = False,
                 layer_resolve: bool = True, pin: bool = True, residency: bool = True):
        self.refs, self.top_k, self.budgets = tensors, top_k, budgets
        self.fds = {ref.file: os.open(ref.file, os.O_RDONLY) for ref in tensors.values()}
        self.min_slots = floor_slots(top_k, min_slots)
        self.nocache, self.threads, self.layer_resolve = nocache, max(1, int(threads)), layer_resolve
        self.pin, self.residency = bool(pin), bool(residency)
        self.ids_memo = None            # (array, ids): mlx-vlm hands the same array to a layer
        if nocache:
            for fd in self.fds.values():        # the arena is the cache, not the page cache
                fcntl.fcntl(fd, F_NOCACHE, 1)
                fcntl.fcntl(fd, F_RDAHEAD, 0)
        self.pool = ThreadPoolExecutor(max_workers=self.threads) if self.threads > 1 else None
        # a layer's projections route the same experts, so one resolve fills the layer's arenas
        self.group = {n: [n] + [m for m in tensors if m.split(".")[1] == n.split(".")[1] and m != n]
                      for n in tensors}
        self.plan = plan(tensors, self.budgets, self.min_slots, stream_rows)
        self.slots = {n: p[0] for n, p in self.plan.items()}
        # the tensors that stage a call instead of caching: a single-row slice and no budget
        self.stream = {n: self.slots[n] for n in tensors
                       if not self.budgets[n] and math.prod(tensors[n].shape[1:-1]) == 1}
        self.arenas, self.hot, self.free = {}, {}, {}
        self.hit = self.miss = self.bytes_read = self.resolves = 0
        for name, ref in tensors.items():
            n = self.plan[name][0]
            per = bytes_per_slot(ref.dtype, ref.shape)
            shape = [n] + list(ref.shape[1:-1]) + [bytes_per_row(ref.dtype, ref.shape[-1])]
            arr, view = kq.arena_alloc(shape, 1)
            assert math.prod(shape) == n * per, name
            self.arenas[name] = (arr, view)
            if self.pin and view.nbytes:
                self.pin_arena(view)
            if self.residency and view.nbytes:
                kq.residency_insert(arr)
            self.hot[name], self.free[name] = OrderedDict(), list(range(n))
            if n and n >= ref.shape[0]:     # an arena the size of the table is filled once, here
                got = os.preadv(self.fds[ref.file], [view[: ref.shape[0] * per]], ref.offset)
                assert got == ref.shape[0] * per, (name, got)
                self.bytes_read += got
                self.hot[name] = OrderedDict((e, e) for e in range(ref.shape[0]))
                self.free[name] = list(range(ref.shape[0], n))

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
        ids = mx.array(indices).reshape(-1).tolist()
        self.ids_memo = (indices, ids)
        return ids

    def slots_for(self, name, ids) -> list:
        """Engine ids -> arena slots, in the order asked. Whole-call, so eviction can skip what this
        call is about to use, and distinct, because a call routes to the same hot expert from
        several rows all the time."""
        ids = [int(i) for i in (ids.tolist() if hasattr(ids, "tolist") else ids)]
        want = ids
        self.resolves += 1
        if name in self.stream:                       # no cache: every lookup is a read
            assert len(want) <= self.stream[name], f"{name}: {len(want)} rows in a staged arena"
            self.miss += len(want)
            self.read_many([(name, e, i) for i, e in enumerate(want)])
            return list(range(len(want)))             # slot == position in the call
        want = list(dict.fromkeys(want))
        group = self.group[name] if self.layer_resolve else [name]
        if len(want) > min(self.slots[n] for n in group):
            group = [name]    # a set one arena fits can overflow a sibling's smaller one
        self.read_many([job for n in group for job in self.reserve(n, want)])
        return [self.hot[name][i] for i in ids]

    def reserve(self, name, want) -> list:
        """One tensor's LRU pass over a call's distinct ids: hits move to the end of the LRU,
        misses get a slot and come back as read jobs."""
        hot, free, jobs = self.hot[name], self.free[name], []
        assert len(want) <= len(hot) + len(free), \
            f"{name}: {len(want)} distinct in a {len(hot) + len(free)}-slot arena"
        for e in want:
            if e in hot:
                hot.move_to_end(e)                    # the Zipf head should stay put
                self.hit += 1
                continue
            if free:
                slot = free.pop(0)
            else:
                victim = next((k for k in hot if k not in want), None)
                assert victim is not None, f"{name}: nothing to evict that this call wants"
                slot = hot.pop(victim)                # the victim's slot is the room
            jobs.append((name, e, slot))
            hot[e] = slot
            self.miss += 1
        return jobs

    def read_many(self, jobs) -> None:
        """A call's misses, read concurrently -- lanes are the only queue depth there is (macOS has
        no io_uring; pread releases the GIL, so threads are the lanes)."""
        if not jobs:
            return
        if self.pool is None or len(jobs) == 1:
            for job in jobs:
                self.read(*job)
            return
        list(self.pool.map(lambda job: self.read(*job), jobs))

    def read(self, name, expert, slot) -> None:
        """One row's byte range, off the file, into the slot that holds it."""
        ref = self.refs[name]
        per = bytes_per_slot(ref.dtype, ref.shape)
        view = self.arenas[name][1]
        got = os.preadv(self.fds[ref.file], [view[slot * per:(slot + 1) * per]], ref.offset + expert * per)
        assert got == per, (name, expert, got, per)
        self.bytes_read += got

    def resident_bytes(self) -> int:
        """What the arenas hold -- the same arithmetic the plan uses, so the two cannot disagree."""
        return sum(slots * per for slots, per in self.plan.values())
