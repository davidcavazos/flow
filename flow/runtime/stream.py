"""The streaming budgets: what can live on SSD, and what the caller allowed each kind to keep.

Both formats answer the same question the same way: the spec names the streamable tensors and the
budget each answers to (``expert``, ``ngram``), and the caller's flags set the budgets. The stores
read these numbers, so nothing format-specific happens past the spec.

A budget is clamped at both ends. Under the floor -- the smallest set a call can route through, since
a call routes ``top_k`` of a stack and needs somewhere to land them -- it is raised to the floor, so
zero means the floor and not nothing. Over the size of the set it is lowered to the set, and a budget
covers the set is full residency: nothing streams, and the budget allocates nothing it will not
use. A negative budget asks for full residency outright. (mlx-vlm reads its own zero as full
residency; flow's zero is the floor, so the clamp happens here, before mlx-vlm sees the number.)

The expert budget is a **pool**: the memory limit leaves a share for the expert cache and the KV
together (after the resident set, the hybrid layers' constant state and the n-gram cache), and the
expert cache takes whatever the context has not used yet. It starts at its ceiling -- the ask
(``max_expert_cache_gb``) or the pool, less one block of context the run always keeps -- and shrinks
by ``pool_block_size_mb`` blocks as the context grows, so the two stay inside the pool. The n-gram
budget is fixed by its flag. :func:`pool_params` gives a run's fixed pool numbers once, so the
per-token shrink check is arithmetic.

One definition, used by the stores, the run guard, the server's ledger and ``flow inspect``, so the
four cannot disagree. Which names may stream at all is the spec's decision
(:meth:`flow.spec.ModelSpec.plan_streams`, format-agnostic); what actually streams is decided here,
against the budgets.
"""

import math
from typing import Optional

from mlx.utils import tree_flatten

from flow import log
from flow.settings import Settings
from flow.util import human_bytes
from . import experts, partition, store


_capped: set = set()          # expert-cache ceilings already warned about, so the warning is once

# what an activation element costs: f32, because the activations take the parameters' dtype, not
# the weights' quantized one
ACT_BYTES = 4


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
    no ``S^2`` term), and the logits are one token per chunk (``logits_to_keep=1`), so the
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


def prefill_act(spec, settings: dict) -> int:
    """The activations the prefill chunk allocates, in bytes: its tokens x what one costs."""
    return prefill_batch(spec, settings) * act_per_token(spec)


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


def per_token(spec, settings: dict) -> int:
    """What one cached token costs, at the settings' KV width."""
    dtype = spec.kv_dtype(settings.get("kv_bits"))
    return spec.kv_bytes_per_token(dtype, dtype)


def block_bytes(settings: dict) -> int:
    """One expert/context pool shrink block, in bytes (``pool_block_size_mb``)."""
    return int(float(settings.get("pool_block_size_mb", Settings().pool_block_size_mb)) * 1e6)


def ngram_budget(spec, settings: dict) -> int:
    """The n-gram kind's clamped budget (floor..set), from ``ngram_cache_gb``. The n-gram cache is
    fixed -- it is not part of the expert/context pool."""
    sizes_, floors = sizes(spec), minimum(spec, settings)
    if "ngram" not in sizes_:
        return 0
    asked = int(float(settings.get("ngram_cache_gb", 0)) * 1e9)
    return sizes_["ngram"] if asked < 0 else max(floors["ngram"], min(asked, sizes_["ngram"]))


def vision_loaded(spec, settings: dict) -> bool:
    """Whether the vision tower loads. ``auto``: the mmproj beside the model; ``on``: forced (the
    loader raises when there is none); ``off``: never; a PATH: that file."""
    mode = str(settings.get("vision", Settings().vision)).strip().lower()
    if mode == "off":
        return False
    if mode == "auto":
        return bool(spec.vision.get("path"))
    return True                                  # on, or a PATH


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


def experts_resident(spec, settings: dict) -> bool:
    """Whether the experts are fully resident -- no expert cache streaming, so MTP drafts fast. A
    dense model has no expert cache.

    Weighing the pool this way rather than through :func:`pool` is what keeps the MTP decision from
    being circular: the pool's resident set depends on this answer, and the prefill reserve it
    subtracts depends on the pool. Both are left out -- an estimate a few hundred MB rough on a
    decision that is already a coarse one."""
    set_size = sizes(spec).get("expert", 0)
    if not set_size:
        return True
    if minimum(spec, settings).get("expert", 0) >= set_size:
        return True                            # the floor alone covers the set
    asked = settings.get("max_expert_cache_gb")
    pool_ = _pool_raw(spec, settings, _resident_excluding(spec, settings, mtp=False))
    if pool_ is None:
        return asked is None or float(asked) * 1e9 >= set_size
    return max(pool_ - block_bytes(settings), 0) >= set_size


def mtp_loaded(spec, settings: dict) -> bool:
    """Whether the MTP drafter loads. ``auto``: when the file carries a block mlx-vlm can draft with
    and the experts are fully resident -- an expert cache makes drafting slow, so auto is off then;
    ``on``: forced; ``off``: never; a PATH: that file."""
    from . import mtp as mtp_mod
    mode = mtp_mod.mode(settings)
    if mode == "off":
        return False
    if mode in ("auto", "on"):
        if not mtp_mod.available(spec):
            return False
        return experts_resident(spec, settings) if mode == "auto" else True
    return True                                  # a PATH


def _resident_excluding(spec, settings: dict, mtp: bool) -> int:
    """The resident set with the vision tower out when it is not loaded, and the MTP drafter's bytes
    out when ``mtp`` says so."""
    return (spec.resident_bytes
            - (0 if vision_loaded(spec, settings) else spec.vision.get("bytes", 0))
            - (0 if mtp else spec.mtp.get("bytes", 0)))


def resident_loaded(spec, settings: dict) -> int:
    """The resident bytes actually loaded: the spec's resident set minus the vision tower and MTP
    drafter the settings leave out. The pool and the cost count this, not ``resident_bytes``, so a
    run that does not load them is not charged for them."""
    return _resident_excluding(spec, settings, mtp_loaded(spec, settings))


def checkpoint_bytes(spec, settings: dict) -> int:
    """The memory the conversation's checkpoints reserve: every mark holds the hybrid layers'
    recurrent state (:func:`kv_state_bytes`), and the session keeps ``checkpoints`` of them. Zero
    without hybrid layers -- a pure attention cache trims all the way back, so a mark holds
    nothing."""
    n = max(1, int(settings.get("checkpoints", Settings().checkpoints) or 0))
    return n * spec.kv_state_bytes()


def _pool_raw(spec, settings: dict, resident: Optional[int] = None):
    """The pool before the prefill activations are taken out of it -- what :func:`prefill_batch`
    sizes a chunk against, so the two cannot recurse."""
    limit = settings.get("memory_limit_gb")
    if not limit:
        return None
    if resident is None:
        resident = resident_loaded(spec, settings)
    return (int(limit * 1e9) - resident - spec.kv_state_bytes()
            - ngram_budget(spec, settings) - checkpoint_bytes(spec, settings))


def pool(spec, settings: dict, resident: Optional[int] = None):
    """The expert/context pool: what the memory limit leaves for the expert cache and the KV
    together, after the resident set (vision and MTP counted only when loaded), the hybrid layers'
    constant state, the n-gram cache, the conversation's checkpoints and the prefill chunk's
    activations. ``None`` when there is no limit -- no pool to divide, the expert cache is fixed.
    ``resident`` overrides the loaded resident (the MTP decision measures the pool before MTP is
    added).

    The activations are reserved here rather than borrowed during prefill: taking them from the
    expert cache and giving them back would mean freeing and reallocating every arena per turn, and
    the cache would then be empty at the start of every prefill -- the one moment it is used."""
    p = _pool_raw(spec, settings, resident)
    return None if p is None else max(p - prefill_act(spec, settings), 0)


def staging_bytes(spec, settings: dict) -> int:
    """The prefill staging buffers ``prefill_read_ahead`` keeps in flight: ``read_ahead + 1`` rotating
    buffers per distinct expert shape, each holding one fit's worth (the arena's slot count) of that
    shape's wire bytes. Predicted from the config so the budget counts it against the limit; zero
    when read-ahead is off or the experts are fully resident (the wide path never stages then).
    The runtime cache shrinks to make room for staging, so the slot count is the fixed point:
    cache = pool - (ahead+1)*cache, i.e. cache = pool/(ahead+2)."""
    ahead = max(0, int(settings.get("prefill_read_ahead", Settings().prefill_read_ahead)))
    names = sorted(n for n, k in spec.stream_kinds.items() if k == "expert")
    if not names or ahead == 0:
        return 0
    set_size = sizes(spec).get("expert", 0)
    p = pool(spec, settings)
    if p is None:
        asked = settings.get("max_expert_cache_gb")
        budget = set_size if asked is None else min(int(float(asked) * 1e9), set_size)
    else:
        budget = max(p // (ahead + 2), minimum(spec, settings).get("expert", 0))
    if set_size and budget >= set_size:          # fully resident: no streaming, nothing staged
        return 0
    groups = store.groups_of(spec, names, "expert")
    capacity = {g: (len(s["items"]), s["per_item"]) for g, s in groups.items()}
    slots = store.allocate_slots(capacity, {g: budget for g in groups},
                                 store.floor_slots(spec.top_k(),
                                                   int(settings.get("min_slots", Settings().min_slots))))
    per_key = {}
    for g, s in groups.items():
        per_key[(tuple(s["shape"]), s["itemsize"], s["codec"], slots[g])] = slots[g] * s["per_item"]
    return (ahead + 1) * sum(per_key.values())


def expert_cache_max(spec, settings: dict, resident: Optional[int] = None) -> int:
    """The expert cache's ceiling: the ask (``max_expert_cache_gb``) or the whole pool when unset,
    capped at the size of the set (full residency) and at the pool less one block -- the block of
    context the run always keeps, so the first turn never has to shrink -- and floored at the
    routable minimum. Warns when the ask is capped by the budget."""
    set_size = sizes(spec).get("expert", 0)
    if not set_size:
        return 0
    floor = minimum(spec, settings).get("expert", 0)
    asked = settings.get("max_expert_cache_gb")
    p = pool(spec, settings, resident)
    if p is None:
        cap = set_size if asked is None else min(int(float(asked) * 1e9), set_size)
    else:
        # the prefill staging is not carved here: budget_at already holds the expert cache plus the
        # KV inside pool - staging (pool_params), and cost/max_context charge the staging itself.
        # Reserving it here too would recurse (pool -> resident -> mtp -> experts_resident -> here).
        ceiling = max(p - block_bytes(settings), 0)
        cap = min(ceiling, set_size) if asked is None \
            else min(int(float(asked) * 1e9), ceiling, set_size)
        if asked is not None and int(float(asked) * 1e9) > ceiling and ceiling not in _capped:
            _capped.add(ceiling)                    # warn once per ceiling, not per call
            log.warning(f"max_expert_cache_gb {asked} capped to {human_bytes(ceiling)} -- the "
                        f"budget keeps one pool block for context")
    return max(cap, floor)


def expert_budget(spec, settings: dict, ctx: int) -> int:
    """The expert cache at this context: the largest block step down from the ceiling the KV at
    ``ctx`` still leaves room for, floored at the routable minimum. Full residency (ceiling over the
    set) is fixed -- there is no store to shrink. No pool (no limit) is fixed at the ceiling."""
    if not sizes(spec).get("expert", 0):
        return 0
    return budget_at(pool_params(spec, settings), ctx)


def budget_at(params: dict, ctx: int) -> int:
    """The expert cache at this context, from :func:`pool_params`' fixed numbers -- arithmetic only,
    so a per-token shrink check can call it without recomputing the spec's sizes."""
    e_max, p = params["e_max"], params["pool"]
    if e_max >= params["set_size"] or p is None:
        return e_max
    kv = params["per_token"] * ctx
    if e_max + kv <= p:
        return e_max
    k = math.ceil((e_max + kv - p) / params["block"])
    return max(e_max - k * params["block"], params["floor"])


# the chunk's width, bounded at both ends. 64 is below one call's worth of routing; 4096 is where
# the measured throughput curve flattens (16k prompt: 2048 -> ~180, 3072 -> ~185 tok/s), so past it
# the chunk buys nothing and only costs activations.
BATCH_MIN, BATCH_MAX = 64, 4096


def prefill_batch(spec, settings: dict) -> int:
    """The prefill chunk size. ``prefill_batch_size`` set -> that; None -> the share of the room
    :data:`Settings.expert_cache_share` leaves the cache, which takes the rest; no limit -> 2048.
    The activations a chunk allocates are the one cost the budget cannot pin down (they depend on
    what mlx allocates per step), so the per-token estimate is rough -- best effort, and
    ``--prefill-batch-size`` overrides it.

    The split is a measured trade, not a guess: over an 8x cache range decode moves +13-25% and
    prefill -45 to -70%, so the balanced point sits well below half, and the knob is there to move
    it either way. A dense model has no cache to give, so its room is split as it was."""
    asked = settings.get("prefill_batch_size")
    if asked:
        return int(asked)
    limit = settings.get("memory_limit_gb")
    if not limit:
        return 2048
    per_token = act_per_token(spec)
    # what the chunk can take is the pool less what the run cannot give up: the expert cache's floor
    # (a call routes top_k of them, so it needs slots even at zero budget) and one block of KV.
    share = min(max(float(settings.get("expert_cache_share",
                                       Settings().expert_cache_share) or 0.0), 0.0), 1.0)
    held = (minimum(spec, settings).get("expert", 0)
            + (block_bytes(settings) if sizes(spec).get("expert", 0) else 0))
    room = max((_pool_raw(spec, settings) or 0) - held, 0)
    chunk = room * (1 - share) if sizes(spec).get("expert", 0) else room // 2
    return max(BATCH_MIN, min(BATCH_MAX, int(chunk // per_token)))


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


def token_cycle_bytes(spec, settings: dict) -> int:
    """One token cycle of experts, in bytes: ``min(top_k, n_experts)`` experts' worth of wire bytes.
    The cache size at which a decode token's experts are all resident; below it a
    least-recently-used cache evicts precisely what it is about to read next, and the hit rate goes
    to zero rather than down (bmoe's cliff)."""
    set_size = sizes(spec).get("expert", 0)
    n = spec.summary()["experts"] or 1
    return int(set_size / n * min(spec.top_k(), n))


def plateau(spec, settings: dict) -> int:
    """The cache to rebuild to after a prefill: ``expert_cache_cycles`` token cycles, at least the
    routable floor. Below one cycle the cache serves nothing, so this is the smallest size worth
    rebuilding to -- and where the floor is above the cycle, as it is on every model whose
    ``min_slots`` and ``2*top_k`` agree, the floor is the target."""
    cycles = float(settings.get("expert_cache_cycles", Settings().expert_cache_cycles) or 1.0)
    return max(int(token_cycle_bytes(spec, settings) * cycles),
               minimum(spec, settings).get("expert", 0))


def _traffic(cache: int, set_size: float) -> float:
    """Seconds of memory traffic per byte of the expert set, at this cache size: a resident expert is
    copied, a miss is read, and the two cost different amounts."""
    hit = min(1.0, HIT_SHARE * cache / set_size) if set_size else 0.0
    return (1 - hit) / READ_BANDWIDTH + hit / COPY_BANDWIDTH


def _prefill_seconds(prompt_tokens: int, batch: int, set_size: float, cache: int) -> float:
    """What one prefill costs at this chunk width and cache size."""
    return prompt_tokens / max(batch, 1) * set_size * _traffic(cache, set_size)


def plan_prefill(spec, settings: dict, prompt_tokens: int, params: dict) -> dict:
    """One turn's prefill: ``{batch, cache, rebuild, why}``, from ``pool_params``' fixed numbers --
    arithmetic only, so a turn cannot recompute the spec's sizes.

    Dropping the cache buys a wider chunk and costs what the cache was serving: the wide path copies
    residents out of the arena instead of re-reading them (:meth:`Store.read_staging`), and a resize
    empties it, so the prefill starts cold either way. It is worth it when the prompt is long enough
    that the chunk's saving beats the resize and the warmup that follows -- minutes-long prefills,
    where the warmup is noise; seconds-long ones, where it is the whole story. The token count is
    known before the prefill starts, so the decision is arithmetic, not a guess.

    ``cache`` is the budget to resize to before the prefill (None keeps it), ``rebuild`` the budget
    to give back after.
    """
    mode = str(settings.get("cache_for_prefill", Settings().cache_for_prefill)).strip().lower()
    if mode not in ("auto", "keep", "drop"):
        raise ValueError(f"cache_for_prefill {mode!r}: auto, keep or drop")
    base = prefill_batch(spec, settings)
    set_size, pool_ = params["set_size"], params["raw"]
    if mode == "keep" or not set_size or pool_ is None:
        return {"batch": base, "cache": None, "rebuild": None,
                "why": "no expert cache" if not set_size or pool_ is None else "cache_for_prefill keep"}
    # the cache is resized to the smallest size that still serves decode: one cycle, at least the
    # floor. The arena is the staging buffer's size, so this is one fit's worth, not nothing.
    target = min(params["e_max"], plateau(spec, settings))
    kv = params["per_token"] * prompt_tokens
    # what the chunk can take is the pool before the base chunk's reservation: a wider chunk gives
    # its own reservation back, so counting it twice would charge the drop for memory it frees
    fits = max((params["raw"] - target - kv) // act_per_token(spec), 1)
    if mode == "drop" or (fits > base and _prefill_seconds(
            prompt_tokens, base, set_size, params["e_max"])
            > (_prefill_seconds(prompt_tokens, fits, set_size, target)
               + ((params["e_max"] - target)
                  + WARMUP_TOKENS * set_size / (spec.summary()["experts"] or 1))
               / READ_BANDWIDTH * DROP_MARGIN)):
        return {"batch": max(fits, base) if mode == "drop" else fits, "cache": target,
                "rebuild": max(target, budget_at(params, prompt_tokens)),
                "why": "cache_for_prefill drop" if mode == "drop"
                else "the wider chunk costs no hits and pays for the rebuild"}
    return {"batch": base, "cache": None, "rebuild": None,
            "why": "the cache serves the prefill; the chunk does not pay for losing it"}


def resize_at(spec, settings: dict, params: dict) -> int:
    """The prompt length at which the resize starts paying, or 0 when it never does.

    Solved from the price rather than searched for. Both sides are linear in the token count, so the
    resize pays once ``N > W / gap``, where ``W`` is the resize's own cost and ``gap`` is what the
    wider chunk saves per token. ``gap`` depends on the KV at ``N`` -- the context eats the room the
    wider chunk needs -- so the two are solved together, which converges in a couple of steps.

    An estimate: the price is already an upper bound on the saving, and the real numbers move with
    the hardware. It is here to say which side of the line a prompt is on, not to be exact."""
    set_size, base = params["set_size"], prefill_batch(spec, settings)
    target = min(params["e_max"], plateau(spec, settings))
    experts = spec.summary()["experts"] or 1
    warmup = ((params["e_max"] - target)
              + WARMUP_TOKENS * set_size / experts) / READ_BANDWIDTH * DROP_MARGIN
    n = 1
    for _ in range(4):                        # the KV at N changes the room, so iterate to a fixpoint
        fits = max((params["raw"] - target - params["per_token"] * n)
                   // act_per_token(spec), 1)
        if fits <= base:
            return 0
        gap = set_size * (_traffic(params["e_max"], set_size) / base
                          - _traffic(target, set_size) / fits)
        if gap <= 0:
            return 0
        n = int(math.ceil(warmup / gap))
    return n


def pool_params(spec, settings: dict) -> dict:
    """A run's fixed pool numbers, computed once: the pool, the expert ceiling and floor, the block
    and the per-token KV. The per-token shrink check is then arithmetic against these."""
    p = pool(spec, settings)
    raw = _pool_raw(spec, settings)
    stage = staging_bytes(spec, settings)
    return {"pool": p - stage if p is not None else None,
            # the pool before the base chunk's activation reservation: what a wider chunk can take
            "raw": raw - stage if raw is not None else None,
            "e_max": expert_cache_max(spec, settings),
            "floor": minimum(spec, settings).get("expert", 0),
            "block": block_bytes(settings), "per_token": per_token(spec, settings),
            "set_size": sizes(spec).get("expert", 0)}


def budgets(spec, settings: dict, ctx: int = 0) -> dict:
    """Each kind's budget, clamped: up to the floor, down to the size of the set, and a negative
    budget -- or a budget that covers the set -- is the whole set. The expert takes the pool's share
    at ``ctx`` (its cache shrinks as the context grows); the n-gram takes its flag."""
    sizes_, out = sizes(spec), {}
    for kind in sizes_:
        if kind == "expert":
            out[kind] = expert_budget(spec, settings, ctx)
        else:
            asked = int(float(settings.get(f"{kind}_cache_gb", 0)) * 1e9)
            out[kind] = sizes_[kind] if asked < 0 \
                else max(minimum(spec, settings)[kind], min(asked, sizes_[kind]))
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
    """The largest context that fits: with the expert cache shrunk to its floor, what the pool
    leaves for the KV, capped by the model's own limit. Floored to a multiple of 64 -- the KV block
    boundary -- so the cache never ends mid-block."""
    model_max = spec.max_context()
    limit = settings.get("memory_limit_gb")
    if not limit:
        return int(model_max or 0)
    p = pool(spec, settings)
    if p is None:
        return int(model_max or 0)
    set_size = sizes(spec).get("expert", 0)
    # at the largest context the expert cache is at its floor -- or, when fully resident, fixed at
    # the size of the set, which then rides with the weights rather than the pool
    expert_mem = set_size if set_size and expert_cache_max(spec, settings) >= set_size \
        else minimum(spec, settings).get("expert", 0)
    room = max(int((p - expert_mem - staging_bytes(spec, settings)) / per_token(spec, settings)),
               0) // 64 * 64
    return min(room, model_max) if model_max else room


def context_size(spec, settings: dict) -> int:
    """The context this run uses: what was asked for, clamped to max_context; an unset ask takes
    the most that fits."""
    asked = settings.get("context_size")
    mx = max_context(spec, settings)
    return min(int(asked), mx) if asked else mx


def cost(spec, settings: dict) -> dict:
    """What a run holds in memory at once, and so what the fit check weighs: the resident weights,
    the store's arenas, the KV at this model's context size and cache width, and the prefill
    chunk's activations -- transient, but present on every prefill, and large enough on a wide
    batch to matter. The expert cache is counted at the resolved context, so the arenas and the KV
    together stay inside the pool. All of it config-derived -- nothing has to load.

    The staging buffers and the conversation's marks are left out: both are small next to the
    activation reserve, and :func:`staging_bytes` and :func:`checkpoint_bytes` report them."""
    ctx = context_size(spec, settings)
    sizes_, streaming_ = sizes(spec), set(streaming(spec, settings).values())
    # a kind whose budget covers its set is resident: its bytes ride with the weights, not an arena
    weights = resident_loaded(spec, settings) \
        + sum(s for k, s in sizes_.items() if k not in streaming_)
    arenas = sum(b for k, b in budgets(spec, settings, ctx).items() if k in streaming_)
    kv = per_token(spec, settings) * ctx + spec.kv_state_bytes()
    act = prefill_act(spec, settings)
    return {"weights": weights, "arenas": arenas, "kv": kv, "prefill": act,
            "total": weights + arenas + kv + act}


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
