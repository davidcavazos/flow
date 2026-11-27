"""Run one prompt, mlx-vlm's own way: its ``stream_generate``, its detokenizer, its stopping criteria.

The answer goes to stdout as it streams; everything else -- the timings, the memory ledger, the
sha256 -- goes to stderr, so a pipe gets the answer and nothing else. Prefill and decode are timed
apart because they are different costs (compute-bound versus byte-bound), and averaging them hides
both.
"""

import hashlib
import time

from mlx_vlm.generate import stream_generate
from mlx_vlm.utils import StoppingCriteria

from . import util


def generate(model, prompt: str, settings: dict, on_token=None) -> tuple[str, dict]:
    """``(answer, metrics)``. ``on_token`` is called per chunk, so a caller can stream the answer."""
    tok, net = model.tokenizer, model.model
    # mlx-vlm asks the processor's tokenizer for its stopping criteria, and its own path sets it on
    # the tokenizer it was handed -- so put it there, not on the wrapper in front of it
    backend = getattr(tok, "_tokenizer", tok)
    if getattr(backend, "stopping_criteria", None) is None and backend.eos_token_id is not None:
        backend.stopping_criteria = StoppingCriteria([backend.eos_token_id], tokenizer=backend)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   add_generation_prompt=True, tokenize=False) \
        if tok.chat_template else prompt
    seed = settings.get("seed")
    if seed is not None:
        import mlx.core as mx
        mx.random.seed(int(seed))

    ids = tok(text).input_ids
    n_prompt = len(ids) if isinstance(ids, list) or getattr(ids, "ndim", 1) < 2 else len(ids[0])
    start, first, out, stopped = time.perf_counter(), None, [], False
    try:
        for chunk in stream_generate(net, tok, text,
                                     max_tokens=int(settings.get("max_tokens", 256)),
                                     temperature=float(settings.get("temperature", 0.0)),
                                     top_p=float(settings.get("top_p", 1.0)),
                                     top_k=int(settings.get("top_k", 1)),
                                     min_p=float(settings.get("min_p", 0.0)),
                                     max_kv_size=int(settings.get("ctx_size", 1024))):
            first = first or time.perf_counter()
            out.append(chunk.text)
            if on_token:
                on_token(chunk.text)
    except KeyboardInterrupt:
        stopped = True            # what streamed is the answer; the metrics below report it
    elapsed = time.perf_counter() - start
    prefill_s = (first or start) - start
    n = len(out)
    metrics = {
        "prompt_tokens": n_prompt,
        "tokens": n,
        "prefill_seconds": prefill_s,
        "prefill_tokens_per_second": n_prompt / prefill_s if prefill_s else 0.0,
        # prefill is the prompt through the first token, decode is everything after it
        "decode_seconds": elapsed - prefill_s,
        "decode_tokens_per_second": (n - 1) / (elapsed - prefill_s) if n > 1 and elapsed > prefill_s
        else 0.0,
        "sha256": hashlib.sha256("".join(out).encode()).hexdigest(),
        "stopped": stopped,
    }
    if model.store is not None:
        store = model.store
        calls = store.hit + store.miss
        metrics["store"] = {"hits": store.hit, "misses": store.miss,
                            "hit_percent": 100.0 * store.hit / calls if calls else 0.0,
                            "resolves": store.resolves, "bytes_read": store.bytes_read,
                            "resident_bytes": store.resident_bytes()}
    return "".join(out), metrics
