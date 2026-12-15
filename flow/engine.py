"""The engine: load a plan into a model, run a prompt through it, get data back.

Two sanctioned side effects live here and nowhere else in the engine: ``load`` (it allocates the
tree, sets the memory limit, builds the stores) and ``generate`` (it runs the model). Everything
they produce is data -- a :class:`Model`, a :class:`Metrics` -- and everything they report leaves
through the callbacks the caller passed or the events the CLI registered a renderer for. The
engine never prints.

``Model.generate`` is mlx-vlm's own ``stream_generate`` with flow's guards around it: the seed,
the stopping criteria, the cancellation flag, the KV-quantization guard, the MTP drafter. The
answer keeps its special tokens -- that is mlx-vlm's default, and the chat surface's parser needs
the markers.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

from .plan import generate_args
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
    stopped: bool = False                 # KeyboardInterrupt: what streamed is the answer
    cancelled: bool = False               # the caller's cancel flag stopped the run
    finish_reason: str = ""               # mlx-vlm's last one: "stop", "length", "cancelled"
    stores: dict = field(default_factory=dict)   # {kind: {hits, misses, ...}} -- the whole run
    # the stores' counters split by phase: prefill ended at the first token, decode is what
    # followed. They behave differently, and the split is what localizes a bottleneck.
    prefill_stores: dict = field(default_factory=dict)
    decode_stores: dict = field(default_factory=dict)

    @property
    def prefill_tokens_per_second(self) -> float:
        return self.prompt_tokens / self.prefill_seconds if self.prefill_seconds else 0.0

    @property
    def decode_tokens_per_second(self) -> float:
        return ((self.tokens - 1) / self.decode_seconds
                if self.tokens > 1 and self.decode_seconds else 0.0)

    def explain(self, calls: int = 0, context: int = 0, max_context: int = 0) -> str:
        """What the run cost, the way ``flow run`` and ``flow serve`` print it: prefill and decode,
        each with its throughput and the caches that served it -- the two phases lean on them
        differently, and that is what localizes a bottleneck."""
        from .util import human_bytes, human_count, human_seconds, parts
        name, out = self.name, []
        out.append(f"prefill: {name} -- {human_count(self.prompt_tokens)} tokens, "
                   f"{human_count(self.cached_tokens)} cached "
                   f"in {human_seconds(self.prefill_seconds)}, {self.batches} batches")
        out.append(f"         avg {self.prefill_tokens_per_second:.1f} tok/s, "
                   f"{human_count(self.prompt_tokens)} tokens "
                   f"in {human_seconds(self.prefill_seconds)}")
        out += self._cache_lines(self.prefill_stores, self.prefill_seconds)
        out.append(f"decode:  {name} -- avg {self.decode_tokens_per_second:.1f} tok/s, "
                   f"top {self.top_rate:.1f} tok/s, {self.tokens - 1} tokens "
                   f"in {human_seconds(self.decode_seconds)}")
        out += self._cache_lines(self.decode_stores, self.decode_seconds)
        tail = [f"{self.finish_reason or 'end'} in "
                f"{human_seconds(self.prefill_seconds + self.decode_seconds)}"]
        if self.peak_memory:
            tail.append(f"peak {human_bytes(self.peak_memory)}")
        if calls:
            tail.append(f"{calls} tool calls")
        if context and max_context:
            tail.append(f"ctx {human_count(context)}/{human_count(max_context)}")
        out.append("         " + ", ".join(tail))
        return "\n".join(out)

    def _cache_lines(self, stores: dict, seconds: float) -> list:
        """One line per cache that served this phase: hit rate, read throughput and the share of
        the phase it stalled for -- the wall time in SSD reads and in the D2H sync that drains the
        GPU queue for a layer's routing ids. Reads dominate when the cache is too small, host when
        the per-layer sync floor is the limit. A cache the phase never touched is left out."""
        from .util import human_bytes, parts
        lines = []
        for kind in sorted(stores or {}):
            s = stores[kind]
            calls = s["hits"] + s["misses"]
            if not calls and not s["bytes_read"]:
                continue
            hits = 100 * s["hits"] // calls if calls else 0
            rate = s["bytes_read"] / seconds if seconds else 0
            stalled = s.get("read_seconds", 0.0) + s.get("host_seconds", 0.0)
            lines.append(f"         {kind} {hits}% hits, {human_bytes(rate)}/s reads, "
                         + parts(f"{100 * stalled / seconds:.0f}% stall" if seconds else ""))
        return lines

    def to_dict(self) -> dict:
        return {**self.__dict__,
                "prefill_tokens_per_second": self.prefill_tokens_per_second,
                "decode_tokens_per_second": self.decode_tokens_per_second}


def _store_counters(stores: dict) -> dict:
    """The stores' raw counters, snapshotted -- the per-phase split diffs two of these."""
    out = {}
    for kind, store in sorted(stores.items()):
        s = dict(store.stats()) if hasattr(store, "stats") else {}
        out[kind] = {k: int(s.get(k) or 0)
                     for k in ("hits", "misses", "resolves", "bytes_read", "evictions")}
        out[kind].update({k: float(s.get(k) or 0.0)
                          for k in ("read_seconds", "host_seconds")})
    return out


@dataclass
class Model:
    """A loaded model, ready to run: the tree, its weights, the tokenizer, the stores behind the
    tensors that live on SSD, and the arguments it runs with -- the plan's, ready to merge
    request-level overrides into."""

    spec: ModelSpec
    settings: Optional[Settings] = None
    args: dict = field(default_factory=dict)
    model: object = None
    tokenizer: object = None
    apc: object = None                        # the prefix-cache manager, when checkpoints are on
    stores: dict = field(default_factory=dict)
    keep: object = None                  # what the weights' views look at: the loader's dicts
    drafter: object = None               # the MTP drafter, when the plan resolved to one
    drafter_kind: str = "mtp"
    drafter_keep: object = None          # what the drafter's weights look at
    pool_params: object = None           # the expert/context pool's fixed numbers, computed lazily

    def _shrink_expert_cache(self, ctx: int) -> None:
        """Keep the expert cache inside the pool as the context grows: when the KV at ``ctx`` has
        grown past what the cache leaves room for, drop the cache a pool block (freeing it, then
        allocating fresh and empty -- it warms as the run goes on). Shrinks only: a shorter context
        does not grow it back. The pool numbers are fixed for the run, so per token this is
        arithmetic; the resize itself is the store's."""
        from .runtime import stream
        store = self.stores.get("expert")
        if store is None or self.settings is None:
            return
        if self.pool_params is None:
            self.pool_params = stream.pool_params(self.spec, self.settings.to_dict())
        target = stream.budget_at(self.pool_params, ctx)
        if target < store.budget:
            store.resize(target)

    def generate(self, prompt: str,
                 on_token: Optional[Callable] = None,
                 cancel: Optional[Callable] = None,
                 session=None,
                 **overrides) -> tuple:
        """``(answer, Metrics)`` -- the answer as raw text, special tokens and all.

        ``on_token(text, last)`` is called per chunk, so a caller can stream the answer.
        ``cancel()`` is asked on every token and the run stops at the next one; it goes in through
        mlx-vlm's own stopping criteria, so the generation still ends its own way -- the
        detokenizer finalizes and the prefix cache keeps its checkpoints, which is what lets the
        conversation resume. During prefill the same flag is asked at the checkpoint boundary.
        ``overrides`` are generation arguments (the request's own) and win over the plan's."""
        from mlx_vlm.generate import stream_generate
        from mlx_vlm.utils import StoppingCriteria

        from . import log, progress
        from .runtime import checkpoints, stream

        args = {**self.args, **overrides}
        if self.apc is not None:
            args.setdefault("apc_manager", self.apc)
        if session is not None:
            # the conversation's own cache, reused in place: see flow.runtime.session
            from .runtime import session as sessions
            sessions.install()
            sessions.CURRENT = session
            args["prompt_cache_state"] = session.state
        # the prefill bar is reporting: it shows at info level and above, like the rest
        args["verbose"] = log.enabled("info")
        tok, net = self.tokenizer, self.model
        # mlx-vlm asks the processor's tokenizer for its stopping criteria, and its own path sets
        # it on the tokenizer it was handed -- so put it there, not on the wrapper in front of it
        backend = getattr(tok, "_tokenizer", tok)
        backend = getattr(backend, "tokenizer", backend)   # mlx-vlm asks the tokenizer, not the processor
        if getattr(backend, "stopping_criteria", None) is None and backend.eos_token_id is not None:
            backend.stopping_criteria = StoppingCriteria([backend.eos_token_id], tokenizer=backend)
        criteria = getattr(backend, "stopping_criteria", None)
        if cancel is not None and criteria is not None:
            backend.stopping_criteria = lambda token: bool(criteria(token)) or cancel()
        seed = self.settings.seed if self.settings else None
        if seed is not None:
            import mlx.core as mx
            mx.random.seed(int(seed))
        # mlx quantizes the KV cache in groups along the head, so a head dimension that is no
        # multiple of the group size cannot be quantized -- the cache stays at its own width
        if self.spec.kv_shape()[1] % int(args.get("kv_group_size") or 64):
            for key in ("kv_bits", "kv_key_bits", "kv_value_bits", "quantized_kv_start"):
                args.pop(key, None)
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

        ids = tok(prompt).input_ids
        n_prompt = len(ids) if isinstance(ids, list) or getattr(ids, "ndim", 1) < 2 else len(ids[0])
        progress.note_request(n_prompt)
        # fit the prompt before prefill starts: the exact token count is known, so one resize here
        # keeps the whole prefill inside the pool
        self._shrink_expert_cache(n_prompt)
        import mlx.core as mx
        mx.reset_peak_memory()        # the peak this report quotes is this turn's
        start, first, out, stopped = time.perf_counter(), None, [], False
        cached, reason, top = 0, "", 0.0
        prefill_snap = {}
        batch = int(args.get("prefill_step_size") or 2048)
        window = deque(maxlen=WINDOW)   # the fastest WINDOW-token stretch: one gap is noise
        try:
            for chunk in stream_generate(net, tok, prompt, **args):
                now = time.perf_counter()
                if first is None:                 # the first token ends prefill: snapshot the stores
                    first = now
                    prefill_snap = _store_counters(self.stores)
                window.append(now)
                if len(window) == WINDOW:
                    top = max(top, (WINDOW - 1) / max(now - window[0], 1e-6))
                out.append(chunk.text)
                # decode grows the KV one token at a time: drop the expert cache a block as soon as
                # the context outgrows the room it leaves
                self._shrink_expert_cache(n_prompt + len(out))
                cached = max(cached, int(getattr(chunk, "cached_tokens", 0) or 0))
                if on_token:
                    on_token(chunk.text, bool(getattr(chunk, "finish_reason", None)))
                reason = getattr(chunk, "finish_reason", None) or reason
        except KeyboardInterrupt:
            stopped = True            # what streamed is the answer; the metrics report it
        except checkpoints.Cancelled:
            reason = "cancelled"      # the prefill loop stopped at the last checkpoint boundary
        finally:
            if cancel is not None:
                backend.stopping_criteria = criteria
        final_snap = _store_counters(self.stores)
        elapsed = time.perf_counter() - start
        prefill_s = (first or start) - start
        n = len(out)
        cancelled = bool(cancel is not None and cancel())
        metrics = Metrics(
            name=self.spec.path.stem,
            prompt_tokens=n_prompt, tokens=n,
            prefill_seconds=prefill_s,
            batches=-(-n_prompt // batch),
            top_rate=top,
            peak_memory=mx.get_peak_memory(),
            # prefill is the prompt through the first token, decode is everything after it
            decode_seconds=elapsed - prefill_s,
            cached_tokens=cached,
            stopped=stopped, cancelled=cancelled, finish_reason=reason,
            stores={kind: stream.stats(store)
                    for kind, store in sorted(self.stores.items())} if self.stores else {},
            prefill_stores=prefill_snap,
            decode_stores={kind: {k: final_snap[kind][k] - prefill_snap.get(kind, {}).get(k, 0)
                                  for k in final_snap[kind]} for kind in final_snap})
        return "".join(out), metrics

    def chat(self, messages: list,
             on_token: Optional[Callable] = None,
             cancel: Optional[Callable] = None,
             **overrides) -> tuple:
        """``(answer, Metrics)`` for chat messages: the template renders, ``generate`` runs. The
        caller normalizes the messages (see :mod:`flow.server.app`); parsing the answer is above
        this layer, not in it."""
        tok = self.tokenizer
        template = {key: value for key in Settings.TEMPLATE
                    if self.settings and (value := getattr(self.settings, key)) is not None}
        prompt = (tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                          **template)
                  if tok.chat_template else str(messages[-1].get("content", messages[-1])))
        return self.generate(prompt, on_token=on_token, cancel=cancel, **overrides)


def load(spec: ModelSpec, settings: Optional[Settings] = None) -> Model:
    """The plan's loader: set the memory limit before anything allocates, then let the format
    plugin fill a :class:`Model`. Raises :class:`Unsupported` when the spec says no."""
    import mlx.core as mx

    from .formats import PLUGINS

    settings = settings or Settings()
    if not spec.supported:
        raise Unsupported(f"{spec.path} is not supported: "
                          + "; ".join(spec.gaps or ["no reason given"]))
    values = settings.to_dict()
    budget = settings.budget_gb()
    if budget:
        values["memory_limit_gb"] = budget   # the allocation budget is what the stores measure against
        mx.set_memory_limit(mlx_limit(budget * 1e9,
                                      values.get("memory_limit_headroom_mb")))
    model = PLUGINS[spec.format].load(spec, values)
    model.settings = settings
    model.args = generate_args(spec, settings)
    from .runtime import checkpoints
    model.apc = checkpoints.manager_for(values, model, spec.path.stem)
    return model