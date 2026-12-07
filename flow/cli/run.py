"""``flow run MODEL PROMPT`` -- inspect, plan, load if it fits, run one prompt.

The answer streams to stdout; the plan, the memory ledger, the timings and the sha256 go to stderr,
so a pipe gets the answer and nothing else.
"""

import sys

from flow import log, progress
from flow.engine import Metrics
from flow.inspect import inspect
from flow.plan import PlanError
from flow.settings import add_flags, resolve, typed
from flow.util import GRAY, RESET, human_bytes, human_seconds, memline, sha256, tick


def print_metrics(line: str):
    print(f"{GRAY}{line}{RESET}", file=sys.stderr)


def add(sub, name):
    p = sub.add_parser(name, help="run one prompt")
    p.add_argument("model", help="a path, or an alias from ~/.flow/config.toml")
    p.add_argument("prompt", nargs="?", default="Tell me a short story")
    add_flags(p)
    p.add_argument("--json", action="store_true", help="the metrics as JSON, on stderr")
    return p


def run(args) -> int:
    settings = resolve(request=typed(args), model=args.model)
    log.set_level(settings.logging_level)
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
    plan = spec.plan(settings)
    for line in plan.explain().splitlines():
        print_metrics(line)
    if not plan.fits:
        print("error: model does not fit", file=sys.stderr)
        return 1
    try:
        model = plan.load()
    except PlanError as e:
        print(e, file=sys.stderr)
        return 1
    tick("load")
    print_metrics(memline())

    name = model.spec.path.stem
    progress.start(name, settings.ctx_size, settings.batch_size)
    counter = progress.Counter(settings.batch_size,
                               on_text=lambda text, last: print(text, end="", flush=True))
    answer, metrics = model.chat([{"role": "user", "content": args.prompt}],
                                 on_token=counter.feed)
    print(flush=True)
    if metrics.stopped:
        print_metrics("\nstopped")
    if metrics.cancelled:
        print_metrics("cancelled")
    counter.finish(metrics)
    tick("generate")
    report(metrics, sha256(answer), json=args.json)
    return 130 if metrics.stopped else 0


def report(metrics: Metrics, digest: str, json: bool = False) -> None:
    import json as _json
    if json:
        print(_json.dumps({**metrics.to_dict(), "sha256": digest}, indent=2, default=str),
              file=sys.stderr)
        return
    print_metrics(memline())
    print_metrics(f"prefill: {metrics.prefill_tokens_per_second:.0f} tok/s | "
                  f"{metrics.prompt_tokens} tokens in {human_seconds(metrics.prefill_seconds)}")
    print_metrics(f"decode:  {metrics.decode_tokens_per_second:.0f} tok/s | "
                  f"{metrics.tokens - 1} tokens in {human_seconds(metrics.decode_seconds)}")
    for kind, store in sorted((metrics.stores or {}).items()):
        calls = store["hits"] + store["misses"]
        extra = ", ".join(f"{v} {k}" for k, v in (("evictions", store["evictions"]),
                                                  ("resolves", store["resolves"]),
                                                  (f"{human_bytes(store['bytes_read'])} read",
                                                   store["bytes_read"]),
                                                  (f"{human_bytes(store['resident_bytes'])} resident",
                                                   store["resident_bytes"])) if v)
        print_metrics(f"store:   {kind} {store['hits']}/{calls} hits {store['hit_percent']:.1f}%"
              + (f", {extra}" if extra else ""))
    print_metrics(f"sha256:  {digest[:16]}")