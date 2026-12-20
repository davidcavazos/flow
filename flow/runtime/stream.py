"""The streaming budgets: what may live on SSD, and what each kind is allowed to keep.

:class:`Pool` divides the memory a run shares: what the limit leaves after the resident set, the
hybrid layers' state, the n-gram cache and the conversation's marks, shared by the expert cache and
the KV. It is built once per run from the spec and the settings, in dependency order -- the resident
set, the chunk's activations, the staging buffers, the cache's ceiling -- and every budget is
arithmetic against it, so the per-token shrink check and the plan cannot disagree.

A budget is clamped at both ends: up to the floor (a call routes ``top_k`` of a stack and needs
slots to land them in, so zero means the floor, not nothing) and down to the size of the set (a
budget that covers it is full residency, and allocates nothing it will not use). A negative budget
asks for full residency outright.
"""

import math
from typing import Optional

from mlx.utils import tree_flatten

from flow import log
from flow.settings import Settings
from flow.util import human_bytes
from . import experts, partition, store


# what an activation element costs: f32, because the activations take the parameters' dtype, not
# the weights' quantized one
ACT_BYTES = 4

# the chunk's width, bounded at both ends. 64 is below one call's worth of routing; 4096 is where
# the measured throughput curve flattens (16k prompt: 2048 -> ~180, 3072 -> ~185 tok/s), so past it
# the chunk buys nothing and only costs activations.
BATCH_MIN, BATCH_MAX = 64, 4096

# the SSD read bandwidth the per-turn drop arithmetic prices against, in bytes per second. Measured
# 5-7.6 GB/s; a constant, because the decision is made before the prefill starts and cannot wait
# for a measurement.
READ_BANDWIDTH = 6e9
# what copying a resident expert out of the arena costs per second, against reading it from SSD.
# A copy is RAM against flash, which is the whole reason :meth:`Store.read_staging` copies.
COPY_BANDWIDTH = 2e10
# the share of the expert set a cache of a given size serves: measured 16% at 12% of the set, 27%
# at 17%, 38% at 24% -- routing repeats, so a cache serves a little more than its share.
HIT_SHARE = 1.5
# the slack on the resize's own cost -- the part of the price the model gets wrong. It gates the
# resize, not the whole prefill: multiplying the entire cost instead made the resize almost
# impossible to justify, and the measurements say it should fire (10 GB, share 0.4: the resize gives
# batch 2387 at ~222 tok/s against batch 1494 at ~205).
DROP_MARGIN = 1.8
# the decode tokens a rebuilt cache misses while it warms, priced at one expert's wire bytes each
WARMUP_TOKENS = 64


def act_per_token(spec) -> int:
    """What one prefill token allocates at its peak, in bytes -- derived from the config.

    The peak is the **widest layer's** live intermediates, not the sum over layers: mlx frees each
    layer's tensors before the next and serves the next from the same cached buffers, so the layer
    count does not enter (measured: resetting the peak before every layer of a 40-layer model
    reports zero for all of them). Two terms:

    * the **linear-attention state history** -- the gated-delta-net kernel declares a
      ``(batch, steps, Hv, Dv, Dk)`` output, one recurrent state per token of the chunk, so
      ``Hv*Dv*Dk`` elements per token. On a hybrid this dominates everything else.
    * the **working set** of the widest block: attention's projections and output, a dense MLP's
      gate/up/silu, or an MoE block's, whose routed copies multiply the block by ``top_k``. One at
      a time, so the largest, not the sum.

    Two terms a training-workspace formula would add and mlx-vlm does not pay: the attention score
    matrix is never materialized (:func:`mx.fast.scaled_dot_product_attention` is fused, so there is
    no ``S^2`` term), and the logits are one token per chunk (``logits_to_keep=1``), so the
    vocabulary does not scale with the chunk.

    Measured against four checkpoints -- peak difference against the batch, one chunk per run --
    this is 0.8-2.6x of the measurement. The flat ``1024 bytes per hidden dim`` it replaces was
    1.3-14.7x, and 15x too large on a plain dense model, which spent the difference on context.
    Under-reserving is the dangerous direction (mlx thrashes, then swaps), so the slack belongs to
    ``memory_limit_headroom_mb``, not to a fudge factor here.
    """
    def cfg(key) -> int:
        value = spec._cfg(key)
        if value is None:
            value = (spec._list(key) or [0])[0]       # a per-layer list: its first entry
        return int(value or 0)

    hidden = cfg("hidden_size") or 1
    heads = cfg("num_attention_heads") or 1
    head = cfg("head_dim") or hidden // heads
    kv_heads = cfg("num_key_value_heads") or heads
    top_k = max(1, cfg("num_experts_per_tok"))
    mlp = cfg("moe_intermediate_size") or cfg("intermediate_size")

    working = max(heads * head + 2 * kv_heads * head + 2 * hidden,   # q, k, v, the output
                  top_k * (hidden + 3 * mlp) + hidden)               # gate, up, silu, routed
    state = (cfg("linear_num_value_heads") * cfg("linear_value_head_dim")
             * cfg("linear_key_head_dim"))
    # a config too thin to read charges a few hidden-width tensors, not nothing
    return max((working + state) * ACT_BYTES, 8 * hidden * ACT_BYTES)


def sizes(spec) -> dict:
    """The size of each kind's streamable set, in bytes."""
    out: dict = {}
    for name, kind in spec.stream_kinds.items():
        out[kind] = out.get(kind, 0) + spec.tensors[name].nbytes
    return out


def minimum(spec) -> dict:
    """The floor per kind: the smallest set a call can route through, in bytes -- the store's own
    plan at a zero budget, which is one definition for a stack (a call's worth of slots), for a
    single-row table (an arena to stage the call in) and for the run guard."""
    out: dict = {}
    for kind in sorted({k for k in spec.stream_kinds.values()}):
        names = sorted(n for n, k in spec.stream_kinds.items() if k == kind)
        groups = store.groups_of(spec, names, kind)
        capacity = {g: (len(gspec["items"]), gspec["per_item"]) for g, gspec in groups.items()}
        plan = store.plan(capacity, {g: 0 for g in groups}, store.floor_slots(spec.top_k()),
                          row_items=[g for g in groups if groups[g]["row_item"]])
        out[kind] = sum(slots * per for slots, per in plan.values())
    return out


def block_bytes(settings: dict) -> int:
    """One expert/context pool shrink block, in bytes (``pool_block_size_mb``)."""
    return int(float(settings.get("pool_block_size_mb", Settings().pool_block_size_mb)) * 1e6)


def kv_dtype(spec, settings: dict) -> str:
    """The cache dtype the run uses: what ``kv_bits`` asks for, or f16 when the cache cannot be
    quantized -- which is what the run then falls back to."""
    bits = settings.get("kv_bits")
    if not spec.kv_quantizable(settings.get("kv_group_size")):
        bits = 16
    return spec.kv_dtype(bits)


def per_token(spec, settings: dict) -> int:
    """What one cached token costs, at the dtype the run uses."""
    dtype = kv_dtype(spec, settings)
    return spec.kv_bytes_per_token(dtype, dtype)


def vision_loaded(spec, settings: dict) -> bool:
    """Whether the vision tower is asked for. An ``auto`` model with no mmproj beside it has no
    bytes to count, so this is the setting alone -- :func:`vision_path` resolves the file."""
    return str(settings.get("vision", Settings().vision)).strip().lower() != "off"


def vision_path(spec, settings: dict):
    """The mmproj file to load, or None -- the ``vision`` setting resolved. ``on`` with no mmproj
    beside the model is an error."""
    mode = str(settings.get("vision", Settings().vision)).strip()
    low = mode.lower()
    if low == "off":
        return None
    if low == "auto":
        return spec.vision.get("path")
    if low == "on":
        if not spec.vision.get("path"):
            raise ValueError(f"{spec.path}: vision on, but no mmproj file beside the model")
        return spec.vision["path"]
    return mode                                  # a PATH to an mmproj file


def mtp_loaded(spec, settings: dict, experts_resident: bool) -> bool:
    """Whether the MTP drafter loads. ``auto``: when the file carries a block mlx-vlm can draft with
    and the experts are fully resident -- an expert cache makes drafting slow, so auto is off then;
    ``on``: forced; ``off``: never; a PATH: that file."""
    from . import mtp as mtp_mod
    mode = mtp_mod.mode(settings)
    if mode == "off":
        return False
    if mode in ("auto", "on"):
        return mtp_mod.available(spec) and (experts_resident if mode == "auto" else True)
    return True                                  # a PATH


def checkpoint_bytes(spec, settings: dict) -> int:
    """The memory the conversation's checkpoints reserve: every mark holds the hybrid layers'
    recurrent state (:meth:`flow.spec.ModelSpec.kv_state_bytes`), and the session keeps
    ``checkpoints`` of them. Zero without hybrid layers -- a pure attention cache trims all the way
    back, so a mark holds nothing."""
    n = max(1, int(settings.get("checkpoints", Settings().checkpoints) or 0))
    return n * spec.kv_state_bytes()


class Pool:
    """One run's memory arithmetic, built once from the spec and the settings.

    ``raw`` is the limit less everything the run cannot give up; ``pool`` is what the expert cache
    and the KV share out of it; ``usable`` is that less the staging buffers the read-ahead pipeline
    keeps. ``e_max`` is the cache's ceiling. Everything else -- the chunk, the cache at a context,
    the context that fits, the cost -- is arithmetic against these.
    """

    def __init__(self, spec, settings: dict):
        self.spec, self.settings = spec, settings
        self.sizes = sizes(spec)
        self.minimum = minimum(spec)
        self.block = block_bytes(settings)
        self.per_token = per_token(spec, settings)
        self.set_size = self.sizes.get("expert", 0)
        self.floor = self.minimum.get("expert", 0)
        self.floor_slots = store.floor_slots(spec.top_k())
        self.ngram = ngram_budget(spec, settings)
        self.checkpoints = checkpoint_bytes(spec, settings)
        self.vision_on = vision_loaded(spec, settings)
        vision_out = 0 if self.vision_on else spec.vision.get("bytes", 0)

        # the MTP decision is weighed against a pool holding no drafter, so the order is here rather
        # than a recursion between the two
        self.experts_resident = self._experts_resident(
            self._raw(spec.resident_bytes - vision_out - spec.mtp.get("bytes", 0)))
        self.mtp_on = mtp_loaded(spec, settings, self.experts_resident)
        self.resident = (spec.resident_bytes - vision_out
                         - (0 if self.mtp_on else spec.mtp.get("bytes", 0)))
        self.raw = self._raw(self.resident)
        self.batch = self._prefill_batch()
        self.prefill = self.batch * act_per_token(spec)
        self.pool = None if self.raw is None else max(self.raw - self.prefill, 0)
        self.staging = self._staging()
        self.usable = None if self.pool is None else max(self.pool - self.staging, 0)
        self.raw_usable = None if self.raw is None else max(self.raw - self.staging, 0)
        self.e_max = self._expert_cache_max()
        experts = spec.summary()["experts"] or 1
        self.token_cycle = int(self.set_size / experts * min(spec.top_k(), experts))

    # -- what is loaded, and what the limit leaves ----------------------------------

    def _raw(self, resident: int) -> Optional[int]:
        """The limit less everything the run cannot give up: the resident set, the hybrid layers'
        state, the n-gram cache and the conversation's marks. ``None`` when there is no limit -- no
        pool to divide, the expert cache is fixed."""
        limit = self.settings.get("memory_limit_gb")
        if not limit:
            return None
        return (int(limit * 1e9) - resident - self.spec.kv_state_bytes()
                - self.ngram - self.checkpoints)

    def _experts_resident(self, raw: Optional[int]) -> bool:
        """Whether the experts are fully resident -- no expert cache streaming, so MTP drafts fast.
        A dense model has no expert cache."""
        if not self.set_size or self.floor >= self.set_size:
            return True
        asked = self.settings.get("max_expert_cache_gb")
        if raw is None:
            return asked is None or float(asked) * 1e9 >= self.set_size
        return max(raw - self.block, 0) >= self.set_size

    def _prefill_batch(self) -> int:
        """The prefill chunk size. ``prefill_batch_size`` set -> that; None -> the share of the room
        :data:`Settings.expert_cache_share` leaves the cache, which takes the rest; no limit -> 2048.

        The split is a measured trade, not a guess: over an 8x cache range decode moves +13-25% and
        prefill -45 to -70%, so the balanced point sits well below half, and the knob is there to
        move it either way. A dense model has no cache to give, so its room is split as it was."""
        asked = self.settings.get("prefill_batch_size")
        if asked:
            return int(asked)
        if self.raw is None:
            return 2048
        share = min(max(float(self.settings.get(
            "expert_cache_share", Settings().expert_cache_share) or 0.0), 0.0), 1.0)
        held = self.floor + (self.block if self.set_size else 0)
        room = max(self.raw - held, 0)
        chunk = room * (1 - share) if self.set_size else room // 2
        return max(BATCH_MIN, min(BATCH_MAX, int(chunk // act_per_token(self.spec))))

    def _staging(self) -> int:
        """The prefill staging buffers ``prefill_read_ahead`` keeps in flight: ``read_ahead + 1``
        rotating buffers per distinct expert shape, each holding one fit's worth (the arena's slot
        count) of that shape's wire bytes. Zero when read-ahead is off or the experts are fully
        resident -- the wide path never stages then. The runtime cache shrinks to make room for
        them, so the slot count is the fixed point: cache = pool - (ahead+1)*cache."""
        ahead = max(0, int(self.settings.get("prefill_read_ahead",
                                             Settings().prefill_read_ahead)))
        if not self.set_size or ahead == 0:
            return 0
        if self.pool is None:
            asked = self.settings.get("max_expert_cache_gb")
            budget = (self.set_size if asked is None
                      else min(int(float(asked) * 1e9), self.set_size))
        else:
            budget = max(self.pool // (ahead + 2), self.floor)
        if budget >= self.set_size:                  # fully resident: nothing is staged
            return 0
        names = sorted(n for n, k in self.spec.stream_kinds.items() if k == "expert")
        groups = store.groups_of(self.spec, names, "expert")
        capacity = {g: (len(s["items"]), s["per_item"]) for g, s in groups.items()}
        slots = store.allocate_slots(capacity, {g: budget for g in groups}, self.floor_slots)
        # groups that share a shape, a codec and a slot count share one buffer, so it is counted once
        buffers = {(tuple(s["shape"]), s["itemsize"], s["codec"], slots[g]): slots[g] * s["per_item"]
                   for g, s in groups.items()}
        return (ahead + 1) * sum(buffers.values())

    def _expert_cache_max(self) -> int:
        """The expert cache's ceiling: the ask (``max_expert_cache_gb``) or the whole pool when
        unset, capped at the size of the set (full residency) and at the pool less one block -- the
        block of context the run always keeps, so the first turn never has to shrink -- and floored
        at the routable minimum."""
        if not self.set_size:
            return 0
        asked = self.settings.get("max_expert_cache_gb")
        if self.pool is None:
            cap = (self.set_size if asked is None
                   else min(int(float(asked) * 1e9), self.set_size))
        else:
            ceiling = max(self.pool - self.block, 0)
            cap = (min(ceiling, self.set_size) if asked is None
                   else min(int(float(asked) * 1e9), ceiling, self.set_size))
            if asked is not None and int(float(asked) * 1e9) > ceiling:
                log.warning(f"max_expert_cache_gb {asked} capped to {human_bytes(ceiling)} -- the "
                            f"budget keeps one pool block for context")
        return max(cap, self.floor)

    # -- the caches -----------------------------------------------------------------

    def budget_at(self, ctx: int) -> int:
        """The expert cache at this context: the largest block step down from the ceiling the KV at
        ``ctx`` still leaves room for, floored at the routable minimum. Full residency (the ceiling
        over the set) is fixed -- there is no store to shrink. No pool is fixed at the ceiling."""
        if not self.set_size or self.pool is None or self.e_max >= self.set_size:
            return self.e_max
        kv = self.per_token * ctx
        if self.e_max + kv <= self.usable:
            return self.e_max
        k = math.ceil((self.e_max + kv - self.usable) / self.block)
        return max(self.e_max - k * self.block, self.floor)

    def plateau(self) -> int:
        """The cache to rebuild to after a prefill: ``expert_cache_cycles`` token cycles, at least
        the routable floor. Below one cycle the cache serves nothing, so this is the smallest size
        worth rebuilding to."""
        cycles = float(self.settings.get("expert_cache_cycles",
                                         Settings().expert_cache_cycles) or 1.0)
        return max(int(self.token_cycle * cycles), self.floor)

    def budgets(self, ctx: int = 0) -> dict:
        """Each kind's budget, clamped: up to the floor, down to the size of the set, and a negative
        budget -- or a budget that covers the set -- is the whole set."""
        out = {}
        for kind in self.sizes:
            if kind == "expert":
                out[kind] = self.budget_at(ctx)
            else:
                asked = int(float(self.settings.get(f"{kind}_cache_gb", 0)) * 1e9)
                out[kind] = (self.sizes[kind] if asked < 0
                             else max(self.minimum[kind], min(asked, self.sizes[kind])))
        return out

    def streaming(self) -> dict:
        """``{name: kind}`` for the tensors that will actually stream -- a kind whose budget covers
        its whole set is resident, and goes down the loader's ordinary path."""
        budgets = self.budgets()
        return {n: k for n, k in self.spec.stream_kinds.items() if budgets[k] < self.sizes[k]}

    def caches(self) -> dict:
        """What the caches cost, per kind -- the clamped budget, and nothing for a kind that ends up
        resident, because the resident set already counts it."""
        streaming = set(self.streaming().values())
        return {k: b for k, b in self.budgets().items() if k in streaming}

    def loader_skip(self) -> list:
        """The file names the loader leaves out: a stacked tensor's slices are what streams, so its
        parent leaves too -- loaded, it would sit in memory beside the arena that reads the same
        bytes."""
        streaming = self.streaming()
        return sorted({ref.name for ref in self.spec.tensors.values()
                       if ref.name in streaming
                       or any(s.name in streaming for s in ref.slices)})

    # -- the context and the cost ---------------------------------------------------

    def max_context(self) -> int:
        """The largest context that fits: with the expert cache shrunk to its floor, what the pool
        leaves for the KV, capped by the model's own limit. Floored to a multiple of 64 -- the KV
        block boundary -- so the cache never ends mid-block."""
        model_max = self.spec.max_context()
        if self.pool is None:
            return int(model_max or 0)
        expert_mem = (self.set_size if self.set_size and self.e_max >= self.set_size
                      else self.floor)
        room = max(int((self.pool - expert_mem - self.staging) / self.per_token), 0) // 64 * 64
        return min(room, model_max) if model_max else room

    def context_size(self) -> int:
        """The context this run uses: what was asked for, clamped to :meth:`max_context`; an unset
        ask takes the most that fits."""
        asked = self.settings.get("context_size")
        mx = self.max_context()
        return min(int(asked), mx) if asked else mx

    def cost(self) -> dict:
        """What a run holds in memory at once, and so what the fit check weighs: the resident
        weights, the store's arenas, the KV at this model's context size and cache width, and the
        prefill chunk's activations -- transient, but present on every prefill, and large enough on
        a wide batch to matter. The expert cache is counted at the resolved context, so the arenas
        and the KV together stay inside the pool. All of it config-derived -- nothing has to load.

        The staging buffers and the conversation's marks are left out: both are small next to the
        activation reserve, and :attr:`staging` and :attr:`checkpoints` report them."""
        ctx = self.context_size()
        streaming = set(self.streaming().values())
        weights = self.resident + sum(s for k, s in self.sizes.items() if k not in streaming)
        arenas = sum(b for k, b in self.budgets(ctx).items() if k in streaming)
        kv = self.per_token * ctx + self.spec.kv_state_bytes()
        return {"weights": weights, "arenas": arenas, "kv": kv, "prefill": self.prefill,
                "total": weights + arenas + kv + self.prefill}

    # -- one turn's prefill ---------------------------------------------------------

    def plan_prefill(self, prompt_tokens: int) -> dict:
        """One turn's prefill: ``{batch, cache, rebuild, why}``.

        Dropping the cache buys a wider chunk and costs what the cache was serving: the wide path
        copies residents out of the arena instead of re-reading them
        (:meth:`flow.runtime.store.Store.read_staging`), and a resize empties it, so the prefill
        starts cold either way. It is worth it when the prompt is long enough that the chunk's
        saving beats the resize and the warmup that follows -- minutes-long prefills, where the
        warmup is noise; seconds-long ones, where it is the whole story. The token count is known
        before the prefill starts, so the decision is arithmetic, not a guess.

        ``cache`` is the budget to resize to before the prefill (None keeps it), ``rebuild`` the
        budget to give back after."""
        mode = str(self.settings.get("cache_for_prefill",
                                     Settings().cache_for_prefill)).strip().lower()
        if mode not in ("auto", "keep", "drop"):
            raise ValueError(f"cache_for_prefill {mode!r}: auto, keep or drop")
        base = self.batch
        if mode == "keep" or not self.set_size or self.raw_usable is None:
            return {"batch": base, "cache": None, "rebuild": None,
                    "why": "no expert cache" if not self.set_size
                    else f"cache_for_prefill {mode}"}
        # the cache is resized to the smallest size that still serves decode
        target = self._resize_target()
        kv = self.per_token * prompt_tokens
        # what the chunk can take is the pool before the base chunk's reservation: a wider chunk
        # gives its own reservation back, so counting it twice would charge the drop for memory it
        # frees
        fits = max((self.raw_usable - target - kv) // act_per_token(self.spec), 1)
        if mode == "drop" or (fits > base
                              and self._seconds(base, self.e_max, prompt_tokens)
                              > self._seconds(fits, target, prompt_tokens)):
            return {"batch": max(fits, base) if mode == "drop" else fits, "cache": target,
                    "rebuild": max(target, self.budget_at(prompt_tokens)),
                    "why": "cache_for_prefill drop" if mode == "drop"
                    else "the wider chunk costs no hits and pays for the rebuild"}
        return {"batch": base, "cache": None, "rebuild": None,
                "why": "the cache serves the prefill; the chunk does not pay for losing it"}

    def _resize_target(self) -> int:
        """The cache to rebuild to after a prefill dropped it: the plateau, never above the ceiling."""
        return min(self.e_max, self.plateau())

    def _warmup(self, cache: int) -> float:
        """What dropping the cache to ``cache`` costs and then refilling: the experts it gave up, read
        back, plus the tokens that miss while the cache warms."""
        experts = self.spec.summary()["experts"] or 1
        dropped = (self.e_max - cache) + WARMUP_TOKENS * self.set_size / experts
        return dropped / READ_BANDWIDTH * DROP_MARGIN

    def _seconds(self, batch: int, cache: int, prompt_tokens: int = 0) -> float:
        """What one prefill costs at this chunk width and cache size, plus the resize's own cost and
        the warmup that follows when ``cache`` is below the ceiling."""
        seconds = (prompt_tokens / max(batch, 1) * self.set_size * _traffic(cache, self.set_size))
        return seconds if cache >= self.e_max else seconds + self._warmup(cache)

    def resize_at(self) -> int:
        """The prompt length at which the resize starts paying, or 0 when it never does.

        Solved from the price rather than searched for. Both sides are linear in the token count, so
        the resize pays once ``N > W / gap``, where ``W`` is the resize's own cost and ``gap`` is
        what the wider chunk saves per token. ``gap`` depends on the KV at ``N`` -- the context eats
        the room the wider chunk needs -- so the two are solved together, which converges in a
        couple of steps.

        An estimate: the price is already an upper bound on the saving, and the real numbers move
        with the hardware. It is here to say which side of the line a prompt is on, not to be exact.
        """
        base, target = self.batch, self._resize_target()
        warmup = self._warmup(target)
        n = 1
        for _ in range(4):                    # the KV at N changes the room, so iterate to a fixpoint
            fits = max((self.raw_usable - target - self.per_token * n)
                       // act_per_token(self.spec), 1)
            if fits <= base:
                return 0
            gap = self.set_size * (_traffic(self.e_max, self.set_size) / base
                                   - _traffic(target, self.set_size) / fits)
            if gap <= 0:
                return 0
            n = int(math.ceil(warmup / gap))
        return n


def ngram_budget(spec, settings: dict) -> int:
    """The n-gram kind's clamped budget (floor..set), from ``ngram_cache_gb``. The n-gram cache is
    fixed -- it is not part of the expert/context pool."""
    set_size, floor = sizes(spec).get("ngram", 0), minimum(spec).get("ngram", 0)
    if not set_size:
        return 0
    asked = int(float(settings.get("ngram_cache_gb", 0)) * 1e9)
    return set_size if asked < 0 else max(floor, min(asked, set_size))


def _traffic(cache: int, set_size: float) -> float:
    """Seconds of memory traffic per byte of the expert set, at this cache size: a resident expert is
    copied, a miss is read, and the two cost different amounts."""
    hit = min(1.0, HIT_SHARE * cache / set_size) if set_size else 0.0
    return (1 - hit) / READ_BANDWIDTH + hit / COPY_BANDWIDTH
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
            "host_seconds": float(s.get("host_seconds") or 0.0),
            "shrinks": s.get("shrinks", 0), "shrink_bytes": s.get("shrink_bytes", 0),
            "shrink_seconds": float(s.get("shrink_seconds") or 0.0),
            "syncs": s.get("syncs", 0), "fits": s.get("fits", 0),
            "staged_bytes": s.get("staged_bytes", 0), "peak_set": s.get("peak_set", 0),
            "arena_slots": s.get("arena_slots", 0), "arena_items": s.get("arena_items", 0)}


def setup(model, spec, settings: dict, leaves=None) -> dict:
    """Put the streaming on the tree the loader built: ``{kind: store}``, empty when nothing streams.

    The spec's byte ranges are the whole contract -- nothing is loaded for the store, and nothing is
    copied. The experts go through mlx-vlm's own partition, patch and report (:mod:`flow.runtime.experts`);
    the n-gram table goes through the arena store directly, because mlx-vlm has no version of it, and
    its leaves answer through mlx-kquant's kernels.
    """
    pool = Pool(spec, settings)
    per, streaming_ = pool.budgets(), pool.streaming()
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

    The shards are found by shape -- ``<container>.shards.<j>.weight``, :mod:`flow.runtime.partition`'s rule --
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
