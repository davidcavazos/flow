"""``flow run MODEL PROMPT`` -- inspect, load if it fits, run one prompt.

The answer streams to stdout; the plan, the memory ledger, the timings and the sha256 go to stderr,
so a pipe gets the answer and nothing else.
"""

import sys

from flow import config, generate
from flow.inspect import inspect
from flow.load import Unsupported, load
from flow.util import (GRAY, RESET, human_bytes, human_seconds, memline, tick)

from . import render


def print_metrics(line: str):
    print(f"{GRAY}{line}{RESET}", file=sys.stderr)


def add(sub, name):
    p = sub.add_parser(name, help="run one prompt")
    p.add_argument("model", help="a path, or an alias from ~/.flow/config.toml")
    p.add_argument("prompt", nargs="?", default="Tell me a short story")
    config.add_flags(p)
    p.add_argument("--json", action="store_true", help="the metrics as JSON, on stderr")
    return p


def run(args) -> int:
    render.install()
    settings = settings_for(args)
    try:
        spec = inspect(args.model)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    tick("inspect")
    if not spec.supported:
        print("error: not supported:", file=sys.stderr)
        for gap in spec.gaps:
            print(f"- {gap}", file=sys.stderr)
        return 1
    if not fits(spec, settings):
        print("error: model does not fit", file=sys.stderr)
        return 1
    try:
        model = load(spec, settings)
    except Unsupported as e:
        print(e, file=sys.stderr)
        return 1
    tick("load")
    print_metrics(memline())
    tok = model.tokenizer
    prompt = tok.apply_chat_template([{"role": "user", "content": args.prompt}],
                                     add_generation_prompt=True, tokenize=False,
                                     **generate.template_kwargs(settings)) \
        if tok.chat_template else args.prompt
    answer, metrics = generate.generate(model, prompt, settings,
                                        on_token=lambda t, last: print(t, end="", flush=True))
    print(flush=True)
    if metrics["stopped"]:
        print_metrics("\nstopped")
    if metrics["cancelled"]:
        print_metrics("cancelled")
    tick("generate")
    report(metrics, settings, json=args.json)
    return 130 if metrics["stopped"] else 0


def settings_for(args) -> dict:
    """The config's settings, with what was typed on the command line on top."""
    settings = config.model_settings(args.model)
    settings.update(config.typed(args))
    return settings


def limit_bytes(settings: dict) -> int:
    return int(settings["memory_limit_gb"] * 1e9)


def fits(spec, settings: dict) -> bool:
    """The whole resident set against the limit mlx is running under -- decided before a single byte
    is asked for, and reported either way."""
    from flow import stream
    model_bytes = stream.cost(spec, settings)["total"]
    limit_bytes = settings.get("memory_limit_gb") * 1e9
    print_metrics(f"model: {human_bytes(model_bytes)}")
    print_metrics(f"- resident   {human_bytes(spec.resident_bytes)}")
    for kind, cache_bytes in stream.caches(spec, settings).items():
        if cache_bytes > 0:
            print_metrics(f"- {kind:10} {human_bytes(cache_bytes)}")
    max_context = spec.max_context()
    dtype = spec.kv_dtype(settings.get("kv_bits"))
    kv_bytes = spec.kv_bytes_per_token(dtype, dtype)
    print_metrics(f"kv: {human_bytes(kv_bytes)} per token at {dtype}/{dtype}")
    print_metrics(f"- max context: {max_context} at {human_bytes(max_context * kv_bytes)}")
    ctx_fit_tokens = int((limit_bytes - model_bytes) / kv_bytes / 64) * 64
    ctx_fit_bytes = ctx_fit_tokens * kv_bytes
    print_metrics(f"budget: {human_bytes(model_bytes + max(ctx_fit_bytes, 0))} of {human_bytes(limit_bytes)} limit")
    print_metrics(f"- model  {human_bytes(model_bytes)} minimum")
    print_metrics(f"- kv     {human_bytes(max(ctx_fit_bytes, 0))} ({max(ctx_fit_tokens, 0)} tokens)")
    if ctx_fit_bytes <= 0:
        print_metrics(f"{GRAY}OVER BUDGET: {human_bytes(-ctx_fit_bytes)}")
    return not settings.get("memory_limit_gb") or model_bytes <= limit_bytes


def report(metrics: dict, settings: dict, json: bool = False) -> None:
    import json as _json
    if json:
        print(_json.dumps(metrics, indent=2), file=sys.stderr)
        return
    print_metrics(memline())
    print_metrics(f"prefill: {metrics['prefill_tokens_per_second']:.0f} tok/s | {metrics['prompt_tokens']} "
          f"tokens in {human_seconds(metrics['prefill_seconds'])}")
    print_metrics(f"decode:  {metrics['decode_tokens_per_second']:.0f} tok/s | {metrics['tokens'] - 1} "
          f"tokens in {human_seconds(metrics['decode_seconds'])}")
    for kind, store in sorted((metrics.get("stores") or {}).items()):
        calls = store["hits"] + store["misses"]
        extra = ", ".join(f"{v} {k}" for k, v in (("evictions", store["evictions"]),
                                                  ("resolves", store["resolves"]),
                                                  (f"{human_bytes(store['bytes_read'])} read",
                                                   store["bytes_read"]),
                                                  (f"{human_bytes(store['resident_bytes'])} resident",
                                                   store["resident_bytes"])) if v)
        print_metrics(f"store:   {kind} {store['hits']}/{calls} hits {store['hit_percent']:.1f}%"
              + (f", {extra}" if extra else ""))
    print_metrics(f"sha256:  {metrics['sha256'][:16]}")
