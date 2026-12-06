"""Run one prompt, mlx-vlm's own way: its ``stream_generate``, its detokenizer, its stopping criteria.

The answer goes to stdout as it streams; everything else -- progress, timings, the sha256 -- is
returned as data (metrics) or emitted as events for the CLI to render, so a pipe gets the answer
and nothing else. Prefill and decode are timed apart because they are different costs
(compute-bound versus byte-bound), and averaging them hides both.
"""

import hashlib
import time

from mlx_vlm.generate import stream_generate
from mlx_vlm.utils import StoppingCriteria

from . import checkpoints, config, events, progress, stream


# the thinking settings the chat template reads; unset means the model's own default
TEMPLATE = ("enable_thinking", "thinking_mode", "reasoning_effort", "preserve_thinking")


def template_kwargs(settings: dict) -> dict:
    """The thinking settings to hand the template -- only the ones someone set."""
    return {key: settings[key] for key in TEMPLATE if settings.get(key) is not None}


def mlx_kwargs(settings: dict) -> dict:
    """mlx-vlm's own knobs, passed only when someone set them: the KV quantization, the sampling, and
    the thinking (the markers, the mode, the level -- which the model's own chat template otherwise
    answers for). A bit width of 16 is flow's spelling of an unquantized cache; mlx-vlm wants that
    as no opinion at all."""
    out = {}
    for key in ("kv_bits", "kv_key_bits", "kv_value_bits", "kv_group_size",
                "kv_quant_scheme", "quantized_kv_start",
                "enable_thinking", "thinking_start_token", "thinking_end_token",
                "thinking_mode", "thinking_budget", "preserve_thinking", "reasoning_effort",
                "temperature", "top_p", "top_k", "min_p"):
        if settings.get(key) is not None:
            out[key] = None if key.endswith("_bits") and settings[key] == 16 else settings[key]
    return out


def generate(model, prompt: str, settings: dict, on_token=None, kwargs: dict | None = None,
             name: str = "", cancel=None) -> tuple[str, dict]:
    """``(answer, metrics)``. ``on_token(text, last)`` is called per chunk, so a caller can stream
    the answer; ``kwargs`` are mlx-vlm's own generation arguments (the server's path) and win over
    the settings. The text keeps its special tokens -- that is mlx-vlm's default, and the parser
    needs the markers. Prefill and decode report as they go.

    ``cancel()`` is asked on every token and the run stops at the next one. It goes in through
    mlx-vlm's own stopping criteria, so the generation still ends its own way -- the detokenizer
    finalizes and the prefix cache keeps its checkpoints, which is what lets the conversation
    resume. During prefill the same flag is asked at the checkpoint boundary, and a run that has
    to stop does not start the next chunk (see :mod:`flow.checkpoints`). Either way the metrics
    say so."""
    tok, net = model.tokenizer, model.model
    # mlx-vlm asks the processor's tokenizer for its stopping criteria, and its own path sets it on
    # the tokenizer it was handed -- so put it there, not on the wrapper in front of it
    backend = getattr(tok, "_tokenizer", tok)
    backend = getattr(backend, "tokenizer", backend)   # mlx-vlm asks the tokenizer, not the processor
    if getattr(backend, "stopping_criteria", None) is None and backend.eos_token_id is not None:
        backend.stopping_criteria = StoppingCriteria([backend.eos_token_id], tokenizer=backend)
    criteria = getattr(backend, "stopping_criteria", None)
    if cancel is not None and criteria is not None:
        backend.stopping_criteria = lambda token: bool(criteria(token)) or cancel()
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   add_generation_prompt=True, tokenize=False,
                                   **template_kwargs(settings)) \
        if tok.chat_template else prompt
    seed = settings.get("seed")
    if seed is not None:
        import mlx.core as mx
        mx.random.seed(int(seed))

    ids = tok(text).input_ids
    n_prompt = len(ids) if isinstance(ids, list) or getattr(ids, "ndim", 1) < 2 else len(ids[0])
    start, first, out, stopped = time.perf_counter(), None, [], False
    cached = 0
    batch = int(settings.get("batch_size") or config.DEFAULTS["batch_size"])
    progress.start(name or model.spec.path.stem, int(settings.get("ctx_size", 0)), batch)
    args = {**mlx_kwargs(settings),
            "max_tokens": int(settings.get("max_tokens", config.DEFAULTS["max_tokens"])),
            "max_kv_size": int(settings.get("ctx_size", config.DEFAULTS["ctx_size"])),
            "prefill_step_size": batch,     # the chunk the prefill bar steps by
            "verbose": True,                # mlx-vlm's prefill bar, which flow reformats
            **(kwargs or {})}      # the request's own arguments win
    # mlx quantizes the KV cache in groups along the head, so a head dimension that is no
    # multiple of the group size cannot be quantized -- the cache stays at its own width
    if model.spec.kv_shape()[1] % int(args.get("kv_group_size") or 64):
        for key in ("kv_bits", "kv_key_bits", "kv_value_bits", "quantized_kv_start"):
            args.pop(key, None)
    if model.drafter is not None:
        # speculative decoding: the target verifies every draft token, so the output is the same
        # one greedy decoding gives -- the drafter only buys speed
        args["draft_model"] = model.drafter
        args["draft_kind"] = model.drafter_kind
        # the drafter guesses this many tokens per round besides the bonus; the verify block is
        # drafts + 1 (llama.cpp's --spec-draft-n-max counts drafts the same way)
        drafts = int(settings.get("mtp_drafts", 2) or 0)
        if drafts > 0:
            args["draft_block_size"] = drafts + 1
        # mlx-vlm turns chunked prefill off whenever a drafter is set (hidden capture is model-
        # contract dependent), but MTP needs only the last token's hidden per chunk, and chunking
        # is what keeps a streaming model's prefill inside its budget
        lm = getattr(model.model, "language_model", model.model)
        lm.chunked_prefill_policy = lambda **kw: True
    reason = ""
    try:
        for chunk in stream_generate(net, tok, text, **args):
            first = first or time.perf_counter()
            out.append(chunk.text)
            cached = max(cached, int(getattr(chunk, "cached_tokens", 0) or 0))
            if on_token:
                on_token(chunk.text, bool(getattr(chunk, "finish_reason", None)))
            if len(out) % batch == 0:
                progress.decode(len(out), time.perf_counter() - start)
            reason = getattr(chunk, "finish_reason", None) or reason
    except KeyboardInterrupt:
        stopped = True            # what streamed is the answer; the metrics below report it
    except checkpoints.Cancelled:
        reason = "cancelled"      # the prefill loop stopped at the last checkpoint boundary
    finally:
        if cancel is not None:
            backend.stopping_criteria = criteria
    elapsed = time.perf_counter() - start
    progress.decode(len(out), elapsed, "stopped" if stopped else reason or "end")
    prefill_s = (first or start) - start
    n = len(out)
    cancelled = bool(cancel is not None and cancel())
    if cancelled:
        events.emit("cancel", name=name, prompt_tokens=n_prompt, tokens=n)
    metrics = {
        "cancelled": cancelled,
        "prompt_tokens": n_prompt,
        "tokens": n,
        "prefill_seconds": prefill_s,
        "prefill_tokens_per_second": n_prompt / prefill_s if prefill_s else 0.0,
        # prefill is the prompt through the first token, decode is everything after it
        "decode_seconds": elapsed - prefill_s,
        "decode_tokens_per_second": (n - 1) / (elapsed - prefill_s) if n > 1 and elapsed > prefill_s
        else 0.0,
        "sha256": hashlib.sha256("".join(out).encode()).hexdigest(),
        "cached_tokens": cached,
        "stopped": stopped,
    }
    if model.stores:
        metrics["stores"] = {kind: stream.stats(store)
                             for kind, store in sorted(model.stores.items())}
    return "".join(out), metrics
