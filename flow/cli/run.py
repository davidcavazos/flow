"""``flow run MODEL PROMPT`` -- inspect, load if it fits, run one prompt.

The answer streams to stdout; the plan, the memory ledger, the timings and the sha256 go to stderr,
so a pipe gets the answer and nothing else.
"""

import sys

from flow import config, generate
from flow.store import floor_slots, plan
from flow.util import (GRAY, RESET, human_bytes, human_seconds, memline, tick)

WIDTH = 12


def add(sub, name):
    p = sub.add_parser(name, help="run one prompt")
    p.add_argument("model", help="a path, or an alias from ~/.flow/config.toml")
    p.add_argument("prompt", nargs="?", default="Tell me a short story")
    for flag, help_text in (("--max-tokens", "tokens to generate"),
                            ("--ctx-size", "context size (kv cache)"),
                            ("--moe-cache-gb", "expert arenas, in GB"),
                            ("--ple-cache-gb", "the n-gram table's arena, in GB"),
                            ("--memory-limit-gb", "mlx's memory limit, set before anything allocates"),
                            ("--kv-bits", "KV cache bits: 8 (q8/q8), 4 (q4/q4), 16 (f16)")):
        p.add_argument(flag, type=float if "gb" in flag else int, default=None, help=help_text)
    p.add_argument("--temp", type=float, default=None, help="sampling temperature (0 = greedy)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--json", action="store_true", help="the metrics as JSON, on stderr")
    return p


def run(args) -> int:
    settings = settings_for(args)
    try:
        from flow.inspect import inspect
        spec = inspect(args.model)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    tick("inspect")
    if not spec.supported:
        print("not supported:", file=sys.stderr)
        for gap in spec.gaps:
            print(f"  - {gap}", file=sys.stderr)
        return 1
    if not fits(spec, settings):
        return 1
    from flow.load import Unsupported, load
    try:
        model = load(spec, settings)
    except Unsupported as e:
        print(e, file=sys.stderr)
        return 1
    tick("load")
    print(memline(f" | limit {human_bytes(limit_bytes(settings))}"
                  if settings.get("memory_limit_gb") else ""), file=sys.stderr)
    answer, metrics = generate.generate(model, args.prompt, settings,
                                        on_token=lambda t, last: print(t, end="", flush=True))
    if metrics["stopped"]:
        print("\nstopped", file=sys.stderr)      # Ctrl-C: the run stopped, the metrics still count
    print(flush=True)
    tick("generate")
    report(metrics, settings, json=args.json)
    return 130 if metrics["stopped"] else 0


def settings_for(args) -> dict:
    """The config's settings, with what was typed on the command line on top."""
    settings = config.model_settings(args.model)
    for flag in ("max_tokens", "ctx_size", "moe_cache_gb", "ple_cache_gb",
                 "memory_limit_gb", "kv_bits", "temp", "seed"):
        value = getattr(args, flag, None)
        if value is not None:
            settings["temperature" if flag == "temp" else flag] = value
    return settings


def limit_bytes(settings: dict) -> int:
    return int(settings["memory_limit_gb"] * 1e9)


def fits(spec, settings: dict) -> bool:
    """The whole resident set against the limit mlx is running under -- decided before a single byte
    is asked for, and reported either way."""
    from flow.formats.gguf.load import budgets as budgets_for     # the arch's STREAMED table
    refs = {n: spec.tensors[n] for n in spec.streamed}
    budgets = budgets_for(spec, settings)
    floor = floor_slots(int(spec.summary()["experts_per_token"] or 1),
                        int(settings.get("min_slots", 16)))
    arenas = sum(slots * per for slots, per in plan(refs, budgets, floor).values())
    dtype = spec.kv_dtype(settings.get("kv_bits"))
    kv = spec.kv_bytes_per_token(dtype, dtype) * int(settings.get("ctx_size", 0)) \
        + spec.kv_state_bytes()
    total = spec.resident_bytes + arenas + kv
    line = (f"budget   {human_bytes(spec.resident_bytes)} resident + {human_bytes(arenas)} arenas "
            f"+ {human_bytes(kv)} kv ({spec.kv_layers()} per-token layers x "
            f"{settings.get('ctx_size')}, "
            f"{dtype}) = {human_bytes(total)} against a {human_bytes(limit_bytes(settings))} limit")
    fits_ = not settings.get("memory_limit_gb") or total <= limit_bytes(settings)
    print(f"{line} -> {'fits' if fits_ else 'OVER'}", file=sys.stderr)
    return fits_


def report(metrics: dict, settings: dict, json: bool = False) -> None:
    import json as _json
    if json:
        print(_json.dumps(metrics, indent=2), file=sys.stderr)
        return
    print(memline(f" | limit {human_bytes(limit_bytes(settings))}"
                  if settings.get("memory_limit_gb") else ""), file=sys.stderr)
    print(f"prefill: {metrics['prefill_tokens_per_second']:.0f} tok/s | {metrics['prompt_tokens']} "
          f"tokens in {human_seconds(metrics['prefill_seconds'])}", file=sys.stderr)
    print(f"decode:  {metrics['decode_tokens_per_second']:.0f} tok/s | {metrics['tokens'] - 1} "
          f"tokens in {human_seconds(metrics['decode_seconds'])}", file=sys.stderr)
    store = metrics.get("store")
    if store:
        print(f"store:   {store['hits']}/{store['hits'] + store['misses']} hits "
              f"{store['hit_percent']:.1f}%, {human_bytes(store['bytes_read'])} read, "
              f"{store['resolves']} resolves, {human_bytes(store['resident_bytes'])} resident",
              file=sys.stderr)
    print(f"sha256:  {GRAY}{metrics['sha256'][:16]}{RESET}", file=sys.stderr)
