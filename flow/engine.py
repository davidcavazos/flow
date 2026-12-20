"""The engine: load a plan into a model, run a prompt through it, get data back.

Two sanctioned side effects live here and nowhere else in the engine: ``load`` (it allocates the
tree, sets the memory limit, builds the stores) and ``generate`` (it runs the model). Everything
they produce is data -- a :class:`Model`, a :class:`Metrics`. The engine prints only the prefill
summary, through :mod:`flow.log`, as soon as prefill ends.

``Model.generate`` is mlx-vlm's own ``stream_generate`` with flow's guards around it: the seed,
the stopping criteria, the cancellation flag, the KV-quantization guard, the MTP drafter. The
answer keeps its special tokens -- that is mlx-vlm's default, and the chat surface's parser needs
the markers.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

from .plan import quantized_kv
from .settings import Settings, mlx_limit
from .spec import ModelSpec


WINDOW = 8                       # tokens per window for the top decode rate


class Unsupported(ValueError):
    """The spec says flow cannot serve this model; ``gaps`` says why."""


@dataclass
class Metrics:
    """What a run cost and what came of it -- mlx-vlm's numbers plus flow's own counters.

    The store counters (``stores``) are the streaming engine's: hits and misses, what the caches
    kept, what they read off the SSD. They are the knobs a streaming run is tuned by."""

    name: str = ""
    prompt_tokens: int = 0
    tokens: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    cached_tokens: int = 0
    batches: int = 0                      # prefill chunks the prompt was cut into
    top_rate: float = 0.0                 # the fastest single token, in tok/s
    peak_memory: int = 0                  # peak MLX memory for the turn
    compiles: int = 0                     # kernel shapes compiled this turn (each is a recompile)
    prefill_compiles: int = 0             # ... of them during prefill, and during decode
    decode_compiles: int = 0
    stopped: bool = False                 # KeyboardInterrupt: what streamed is the answer
    cancelled: bool = False               # the caller's cancel flag stopped the run
    finish_reason: str = ""               # mlx-vlm's last one: "stop", "length", "cancelled"
    max_context: int = 0                  # the context size this run is allowed
    stores: dict = field(default_factory=dict)   # {kind: {hits, misses, ...}} -- the whole run
    # the stores' counters split by phase: prefill ended at the first token, decode is what
    # followed. They behave differently, and the split is what localizes a bottleneck.
    prefill_stores: dict = field(default_factory=dict)
    decode_stores: dict = field(default_factory=dict)

    def tail(self, calls: int = 0) -> str:
        """The run's tail: what stopped it, how long it took, what it cost, how full the context
        got -- and the tool calls the answer turned into, when the caller counted them."""
        from .util import human_bytes, human_count, human_seconds
        fields = [f"{self.finish_reason or 'end'} in "
                  f"{human_seconds(self.prefill_seconds + self.decode_seconds)}"]
        if self.peak_memory:
            fields.append(f"peak {human_bytes(self.peak_memory)}")
        if self.compiles:
            fields.append(f"{self.compiles} compiles "
                          f"({self.prefill_compiles} prefill, {self.decode_compiles} decode)")
        if calls:
            fields.append(f"{calls} tool calls")
        context = self.prompt_tokens + self.tokens - 1
        if context and self.max_context:
            fields.append(f"ctx {human_count(context)}/{human_count(self.max_context)}")
        return "        " + ", ".join(fields)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


DETAIL = False                 # ``--metrics``: the full cache line, see :func:`cache_lines`

# the stall that dominates a phase, and the knob that moves it. A percentage says how much time was
# lost; this says what to turn.
KNOBS = {"read": "io_threads, coalesce_reads, max_expert_cache_gb",
         "sync": "the per-layer routing drain",
         "resize": "pool_block_size_mb",
         "compute": "prefill_batch_size"}


def set_detail(on: bool) -> None:
    """Turn the verbose cache line on. Set once from the resolved settings, beside the log level."""
    global DETAIL
    DETAIL = bool(on)


def _stall(s: dict, seconds: float) -> list:
    """``[(share, name)]`` for the three stalls, largest first. The split is SSD reads, the D2H sync
    that drains the GPU queue for a layer's routing ids, and a cache resize -- three different
    causes, and one number for them cannot say which grew."""
    out = [(s.get(k, 0.0) / seconds, name)
           for k, name in (("read_seconds", "read"), ("host_seconds", "sync"),
                           ("shrink_seconds", "resize"))]
    return sorted(((share, name) for share, name in out if share > 0.005), reverse=True)


def cache_lines(stores: dict, seconds: float, tokens: int = 0, detail: Optional[bool] = None) -> list:
    """One line per cache that served a phase: the hit rate, what the phase stalled on, and the
    per-token streaming cost.

    ``tokens`` normalizes the read volume -- the number that says whether a phase was expensive
    because the prompt was long or because the cache was missing. ``detail`` (``--metrics``) adds
    the absolute bytes, the read rate, evictions, misses per token, the sync count and the arena's
    fit against the call's expert set: the diagnostics for a run that is already known to be slow.
    """
    from .util import human_bytes, parts
    detail = DETAIL if detail is None else detail
    lines = []
    for kind in sorted(stores or {}):
        s = stores[kind]
        calls = s["hits"] + s["misses"]
        if not calls and not s["bytes_read"]:
            continue
        hits = 100 * s["hits"] // calls if calls else 0
        stalled = _stall(s, seconds) if seconds else []
        idle = 100 * max(seconds - sum(t * seconds for t, _ in stalled), 0.0) / seconds \
            if seconds else 0
        fields = [f"{kind} {hits}% hits",
                  ", ".join(f"{100 * t:.0f}% {n}" for t, n in stalled),
                  f"{idle:.0f}% compute"]
        if tokens:
            fields.append(f"{human_bytes(s['bytes_read'] / tokens)}/tok")
        if detail:
            rate = s["bytes_read"] / s["read_seconds"] if s.get("read_seconds") else 0
            fields += [parts(f"{human_bytes(s['bytes_read'])} read",
                             f"{human_bytes(rate)}/s of reads"),
                       f"{s['evictions'] / seconds:.0f}/s evictions" if seconds else "",
                       f"{s['misses'] / tokens:.1f} miss/tok" if tokens else ""]
            if s.get("syncs"):
                fields.append(f"{s['syncs']} syncs @ "
                              f"{s.get('host_seconds', 0.0) / s['syncs'] * 1e3:.1f} ms")
            if s.get("fits"):
                fields.append(f"{s['fits']} fits, {human_bytes(s.get('staged_bytes', 0))} staged")
            if s.get("arena_items"):
                fields.append(f"arena {s.get('arena_slots', 0)}/{s['arena_items']}"
                              + (f", peak set {s['peak_set']}" if s.get("peak_set") else ""))
        lines.append("        " + parts(*[f for f in fields if f]))
    return lines


def bottleneck(stores: dict, seconds: float) -> str:
    """What this run stalled on, and the knob that moves it -- one line, for a run that is slow and
    whose cause is not obvious from the lines above."""
    totals = {}
    for s in (stores or {}).values():
        for key, name in (("read_seconds", "read"), ("host_seconds", "sync"),
                          ("shrink_seconds", "resize")):
            totals[name] = totals.get(name, 0.0) + s.get(key, 0.0)
    stalled = sorted(((v / seconds, k) for k, v in totals.items() if v), reverse=True)
    if not stalled or stalled[0][0] < 0.05:
        return ""
    share, name = stalled[0]
    return f"bottleneck: {name} {100 * share:.0f}% -- {KNOBS[name]}"


def report_prefill(prompt_tokens: int, cached: int, seconds: float, stores: dict,
                   batch: int = 0, compiles: int = 0) -> None:
    """The prefill summary, as soon as prefill ends, under the section's header: what it computed
    -- the tokens the cache did not serve -- and the caches that served it. The batch is here
    because it is per turn now, so the plan's line no longer says what ran, and the compiles with
    it: a kernel shape that has to be compiled again is a cost no cache knob touches."""
    from . import log, progress
    from .util import human_count, human_seconds
    progress.clear_bar()
    computed = max(prompt_tokens - cached, 0)
    rate = computed / seconds if seconds else 0.0
    top = progress.run.get("top_prefill") or 0.0
    log.info(f"        avg {rate:.1f} tok/s, top {top:.1f} tok/s, "
             f"{human_count(computed)} tokens in {human_seconds(seconds)}, batch {batch}, "
             f"{compiles} compiles")
    for line in cache_lines(stores, seconds, computed):
        log.info(line)
    if (line := bottleneck(stores, seconds)):
        log.info("        " + line)


# counters that describe the store's shape, not its activity: a phase reports them as they are,
# not as a difference (a difference of two equal counts is zero, which says nothing)
STATIC = ("arena_slots", "arena_items", "peak_set")


def _diff(store: dict, base: dict) -> dict:
    """One store's counters minus another's -- the phase between two snapshots."""
    return {kind: {k: (v if k in STATIC else v - base.get(kind, {}).get(k, 0))
                   for k, v in s.items()}
            for kind, s in store.items()}


def _store_counters(stores: dict) -> dict:
    """The stores' raw counters, snapshotted -- the per-phase split diffs two of these."""
    out = {}
    for kind, store in sorted(stores.items()):
        s = dict(store.stats()) if hasattr(store, "stats") else {}
        out[kind] = {k: int(s.get(k) or 0)
                     for k in ("hits", "misses", "resolves", "bytes_read", "evictions")}
        out[kind].update({k: int(s.get(k) or 0)
                          for k in ("syncs", "fits", "staged_bytes", "arena_slots",
                                    "arena_items", "peak_set")})
        out[kind].update({k: float(s.get(k) or 0.0)
                          for k in ("read_seconds", "host_seconds", "shrink_seconds")})
    return out


@dataclass
class _Turn:
    """One generation's own state: what it started at, what it counted, and what it stopped on.
    ``generate`` fills it and turns it into a :class:`Metrics`."""

    prompt: str
    prompt_tokens: int
    batch: int
    shapes: int                         # the compiled kernel shapes when it started
    start: float
    first: float = None                 # when the first token landed: prefill ended
    out: list = field(default_factory=list)
    stopped: bool = False
    cached: int = 0
    reason: str = ""
    top: float = 0.0
    snap: dict = field(default_factory=dict)          # the stores when prefill ended
    prefill_stores: dict = field(default_factory=dict)
    prefill_compiles: int = 0

    def text(self, stop: list) -> str:
        """The answer, cut before the first stop sequence if there was one."""
        return _cut("".join(self.out), stop)


def _cut(text: str, stop: list) -> str:
    """The text up to the first of ``stop``, which is not part of the answer."""
    at = min((text.find(x) for x in stop if text.find(x) >= 0), default=-1)
    return text[:at] if at >= 0 else text


@dataclass
class Model:
    """A loaded model, ready to run: the tree, its weights, the tokenizer, the stores behind the
    tensors that live on SSD, and the arguments it runs with -- the plan's, ready to merge
    request-level overrides into."""

    spec: ModelSpec
    settings: Optional[Settings] = None
    args: dict = field(default_factory=dict)
    name: str = ""                        # how the run reports this model; the server's entry name
    last_snap: dict = field(default_factory=dict)   # the stores at the last turn's end
    model: object = None
    tokenizer: object = None
    apc: object = None                        # the prefix-cache manager, when checkpoints are on
    stores: dict = field(default_factory=dict)
    keep: object = None                  # what the weights' views look at: the loader's dicts
    drafter: object = None               # the MTP drafter, when the plan resolved to one
    drafter_kind: str = "mtp"
    drafter_keep: object = None          # what the drafter's weights look at
    pool: object = None                  # the run's memory arithmetic, computed lazily
    rebuild_cache: object = None         # the expert cache to give back after this turn's prefill

    def _pool(self):
        """The run's memory arithmetic, computed once per model."""
        from .runtime import stream
        if self.pool is None:
            self.pool = stream.Pool(self.spec, self.settings.to_dict())
        return self.pool

    def _plan_turn(self, prompt_tokens: int) -> dict:
        """This turn's prefill: the chunk size, and the expert cache resized out of its way when the
        wider chunk pays for the rebuild (:meth:`flow.runtime.stream.Pool.plan_prefill`). The chunk
        is passed to mlx-vlm as a per-call override, and the resize is the store's."""
        from . import log
        from .runtime import stream
        from .util import human_bytes
        if self.settings is None:
            return {"batch": int(self.args.get("prefill_step_size") or 2048),
                    "cache": None, "rebuild": None, "why": "no settings"}
        store = self.stores.get("expert")
        plan = self._pool().plan_prefill(prompt_tokens)
        self.args["prefill_step_size"] = plan["batch"]
        self.rebuild_cache = plan["rebuild"]
        if plan["cache"] is not None and store is not None and store.budget > plan["cache"]:
            log.warning(f"expert cache {human_bytes(store.budget)} -> "
                        f"{human_bytes(plan['cache'])} for a {plan['batch']}-token prefill "
                        f"({plan['why']}); rebuilt after it")
            store.resize(plan["cache"])
        return plan

    def _rebuild_cache(self, ctx: int) -> None:
        """Give the expert cache back after a prefill resized it away: decode is what the cache is
        for, and it warms as the run goes on. Rebuilt to what the pool allows at this context, and
        never below the plateau -- below one token cycle it serves nothing."""
        from . import log
        from .util import human_bytes
        target, self.rebuild_cache = self.rebuild_cache, None
        store = self.stores.get("expert")
        if target is None or store is None or store.budget >= target:
            return
        target = max(target, self._pool().budget_at(ctx))
        log.warning(f"expert cache rebuilt {human_bytes(store.budget)} -> {human_bytes(target)} "
                    f"for decode")
        store.resize(target)

    def _shrink_expert_cache(self, ctx: int) -> None:
        """Keep the expert cache inside the pool as the context grows: when the KV at ``ctx`` has
        grown past what the cache leaves room for, drop the cache a pool block (freeing it, then
        allocating fresh and empty -- it warms as the run goes on). Shrinks only: a shorter context
        does not grow it back. The pool numbers are fixed for the run, so per token this is
        arithmetic; the resize itself is the store's."""
        from . import log
        from .util import human_bytes
        store = self.stores.get("expert")
        if store is None or self.settings is None:
            return
        target = self._pool().budget_at(ctx)
        if target < store.budget:
            log.info(f"expert cache {human_bytes(store.budget)} -> {human_bytes(target)}: the "
                     f"context at {ctx} tokens leaves no more room")
            store.resize(target)

    # -- one generation -------------------------------------------------------------

    def _args(self, overrides: dict, cancel, session) -> tuple:
        """The kwargs for this run, and the tokenizer's stopping criteria to put back after it.

        ``overrides`` are the request's own and win over the plan's. The seed is set here, the KV
        guard is applied here, and the drafter's arguments are added here -- everything mlx-vlm's
        ``stream_generate`` reads, decided before the first token."""
        from mlx_vlm.utils import StoppingCriteria

        from . import log
        from .runtime import session as sessions

        stop = [str(x) for x in (overrides.pop("stop", None) or [])]   # flow's own, not mlx-vlm's
        args = {**self.args, **overrides}
        if self.apc is not None:
            args.setdefault("apc_manager", self.apc)
        if session is not None:
            # the conversation's own cache, reused in place: see flow.runtime.session
            sessions.install()
            sessions.CURRENT = session
            args["prompt_cache_state"] = session.state
        # the prefill bar is reporting: it shows at info level and above, like the rest
        args["verbose"] = log.enabled("info")
        # mlx-vlm asks the processor's tokenizer for its stopping criteria, and its own path sets
        # it on the tokenizer it was handed -- so put it there, not on the wrapper in front of it
        backend = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        backend = getattr(backend, "tokenizer", backend)   # mlx-vlm asks the tokenizer, not the processor
        if getattr(backend, "stopping_criteria", None) is None and backend.eos_token_id is not None:
            backend.stopping_criteria = StoppingCriteria([backend.eos_token_id], tokenizer=backend)
        criteria = getattr(backend, "stopping_criteria", None)
        if cancel is not None and criteria is not None:
            # the run stops at the next token, and still ends its own way: the detokenizer
            # finalizes and the prefix cache keeps its checkpoints, which is what lets the
            # conversation resume
            backend.stopping_criteria = lambda token: bool(criteria(token)) or cancel()
        seed = overrides.get("seed", self.settings.seed if self.settings else None)
        if seed is not None:
            import mlx.core as mx
            mx.random.seed(int(seed))
        args = quantized_kv(self.spec, args)
        if self.drafter is not None:
            # speculative decoding: the target verifies every draft token, so the output is the
            # same one greedy decoding gives -- the drafter only buys speed
            args["draft_model"] = self.drafter
            args["draft_kind"] = self.drafter_kind
            drafts = int((self.settings.mtp_drafts if self.settings else 2) or 0)
            if drafts > 0:
                args["draft_block_size"] = drafts + 1
            # mlx-vlm turns chunked prefill off whenever a drafter is set (hidden capture is
            # model-contract dependent), but MTP needs only the last token's hidden per chunk,
            # and chunking is what keeps a streaming model's prefill inside its budget
            lm = getattr(self.model, "language_model", self.model)
            lm.chunked_prefill_policy = lambda **kw: True
        return args, backend, criteria, stop

    def _stream(self, turn: "_Turn", args: dict, on_token, stop: list) -> None:
        """The generation itself, chunk by chunk. The first token ends prefill and is reported;
        every token is timed, watched against the stop sequences and passed to ``on_token``."""
        from mlx_vlm.generate import stream_generate

        from . import progress
        from .runtime import checkpoints, leaves

        shapes_at_start = turn.shapes
        window = deque(maxlen=WINDOW)   # the fastest WINDOW-token stretch: one gap is noise
        try:
            for chunk in stream_generate(self.model, self.tokenizer, turn.prompt, **args):
                now = time.perf_counter()
                if turn.first is None:             # the first token ends prefill: report it
                    turn.first = now
                    turn.snap = _store_counters(self.stores)
                    turn.prefill_stores = _diff(turn.snap, self.last_snap)
                    self.last_snap = turn.snap
                    turn.prefill_compiles = len(leaves.SHAPES) - shapes_at_start
                    report_prefill(turn.prompt_tokens,
                                   int(getattr(chunk, "cached_tokens", 0) or 0),
                                   now - turn.start, turn.prefill_stores, turn.batch,
                                   turn.prefill_compiles)
                    self._rebuild_cache(turn.prompt_tokens)
                window.append(now)
                if len(window) > 1:
                    turn.top = max(turn.top, (len(window) - 1) / max(now - window[0], 1e-6))
                    progress.run["top"] = turn.top
                turn.out.append(chunk.text)
                if stop and any(x in "".join(turn.out) for x in stop):
                    break                         # a stop sequence: the answer ends before it
                # decode grows the KV one token at a time: drop the expert cache a block as soon as
                # the context outgrows the room it leaves
                self._shrink_expert_cache(turn.prompt_tokens + len(turn.out))
                turn.cached = max(turn.cached, int(getattr(chunk, "cached_tokens", 0) or 0))
                if on_token:
                    on_token(chunk.text, bool(getattr(chunk, "finish_reason", None)))
                turn.reason = getattr(chunk, "finish_reason", None) or turn.reason
        except KeyboardInterrupt:
            turn.stopped = True       # what streamed is the answer; the metrics report it
        except checkpoints.Cancelled:
            turn.reason = "cancelled"  # the prefill loop stopped at the last checkpoint boundary

    def _metrics(self, turn: "_Turn", args: dict, cancel) -> Metrics:
        """What the run cost, from the turn's own counters and the stores'."""
        from mlx.core import get_peak_memory

        from .runtime import leaves, stream

        final = _store_counters(self.stores)
        self.last_snap = final
        elapsed = time.perf_counter() - turn.start
        prefill = (turn.first or turn.start) - turn.start
        tokens = len(turn.out)
        compiles = len(leaves.SHAPES) - turn.shapes
        return Metrics(
            name=self.name or self.spec.path.stem,
            prompt_tokens=turn.prompt_tokens, tokens=tokens,
            prefill_seconds=prefill,
            batches=-(-max(turn.prompt_tokens - turn.cached, 0) // turn.batch),
            top_rate=turn.top,
            peak_memory=get_peak_memory(),
            compiles=compiles,
            prefill_compiles=turn.prefill_compiles,
            decode_compiles=compiles - turn.prefill_compiles,
            # prefill is the prompt through the first token, decode is everything after it
            decode_seconds=elapsed - prefill,
            cached_tokens=turn.cached,
            stopped=turn.stopped,
            cancelled=bool(cancel is not None and cancel()),
            finish_reason=turn.reason,
            max_context=int(args.get("max_kv_size") or 0),
            stores={kind: stream.stats(store)
                    for kind, store in sorted(self.stores.items())} if self.stores else {},
            prefill_stores=turn.prefill_stores,
            decode_stores=_diff(final, turn.snap))

    def generate(self, prompt: str,
                 on_token: Optional[Callable] = None,
                 cancel: Optional[Callable] = None,
                 session=None,
                 **overrides) -> tuple:
        """``(answer, Metrics)`` -- the answer as raw text, special tokens and all.

        ``on_token(text, last)`` is called per chunk, so a caller can stream the answer.
        ``cancel()`` is asked on every token and the run stops at the next one.
        ``overrides`` are generation arguments (the request's own) and win over the plan's."""
        from . import progress
        from .runtime import leaves

        args, backend, criteria, stop = self._args(overrides, cancel, session)
        ids = self.tokenizer(prompt).input_ids
        n_prompt = len(ids) if isinstance(ids, list) or getattr(ids, "ndim", 1) < 2 else len(ids[0])
        progress.note_request(n_prompt)
        # size this turn's chunk against the pool, and move the expert cache out of its way when the
        # wider chunk pays for the rebuild: the token count is known before prefill starts
        plan = self._plan_turn(n_prompt)
        import mlx.core as mx
        mx.reset_peak_memory()        # the peak this report quotes is this turn's
        turn = _Turn(prompt, n_prompt, int(plan["batch"]), len(leaves.SHAPES),
                     time.perf_counter())
        try:
            self._stream(turn, args, on_token, stop)
        finally:
            if cancel is not None:
                backend.stopping_criteria = criteria
            if not turn.out and self.rebuild_cache is not None:
                self._rebuild_cache(n_prompt)   # the run died in prefill: give the cache back
        return turn.text(stop), self._metrics(turn, args, cancel)

    def chat(self, messages: list,
             on_token: Optional[Callable] = None,
             cancel: Optional[Callable] = None,
             **overrides) -> tuple:
        """``(answer, Metrics)`` for chat messages: :func:`flow.chat.render` builds the prompt,
        ``generate`` runs it. Parsing the answer is above this layer, not in it."""
        from .chat import render
        prompt = render(self.tokenizer, messages, None, self.settings)
        return self.generate(prompt, on_token=on_token, cancel=cancel, **overrides)


def load(spec: ModelSpec, settings: Settings, args: dict) -> Model:
    """The plan's loader: set the memory limit before anything allocates, then let the format
    plugin fill a :class:`Model` with the plan's own arguments. Raises :class:`Unsupported` when
    the spec says no."""
    import mlx.core as mx

    from .formats import PLUGINS

    if not spec.supported:
        raise Unsupported(f"{spec.path} is not supported: "
                          + "; ".join(spec.gaps or ["no reason given"]))
    from . import install
    install()                            # before the tree is built, so the patches land first
    values = settings.to_dict()
    budget = settings.budget_gb()
    if budget:
        values["memory_limit_gb"] = budget   # the allocation budget is what the stores measure against
        mx.set_memory_limit(mlx_limit(budget * 1e9,
                                      values.get("memory_limit_headroom_mb")))
    model = PLUGINS[spec.format].load(spec, values)
    model.settings = settings
    model.args = args
    model.name = spec.path.stem
    from .runtime import checkpoints
    model.apc = checkpoints.manager_for(values, model, spec.path.stem)
    return model