"""``flow run MODEL PROMPT`` -- inspect, plan, load if it fits, run one prompt.

The answer streams to stdout; the spec, the plan, the timings and the sha256 go to stderr in gray,
so a pipe gets the answer and nothing else. ``--json`` swaps the report for the whole picture as
data.
"""

import sys

from flow import log, progress
from flow.engine import Metrics
from flow.inspect import inspect
from flow.plan import PlanError
from flow.settings import add_flags, resolve, typed
from flow.util import GRAY, RESET, memline, memory_dict, power_mode, sha256, tick


def print_metrics(line: str):
    print(f"{GRAY}{line}{RESET}", file=sys.stderr)


def add(sub, name):
    p = sub.add_parser(name, help="run one prompt")
    p.add_argument("model", help="a path, or an alias from ~/.flow/config.toml")
    p.add_argument("prompt", nargs="?", default="Tell me a short story")
    add_flags(p)
    p.add_argument("--json", action="store_true", help="the whole run as JSON, on stderr")
    return p


def run(args) -> int:
    settings = resolve(request=typed(args), model=args.model)
    log.set_level(settings.logging_level)
    log.set_gray(True)                  # everything on stderr is gray; the answer alone is not
    from flow import engine
    engine.debug_performance = True     # the breakdowns are the point of a single run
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
    for line in spec.explain().splitlines():
        print_metrics(line)
    plan = spec.plan(settings)
    tick("plan")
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
    tick("loaded")
    print_metrics(memline())

    # the run reports the alias it was asked for; a path reports its stem
    from flow.settings import models
    name = args.model if args.model in models() else model.spec.path.stem
    model.name = name
    if model.apc is not None:
        model.apc.flow_name = name
    progress.start(name, plan.context_size, plan.args.get("prefill_step_size"))
    counter = progress.Counter(on_text=lambda text, last: print(text, end="", flush=True),
                               report=False)
    answer, metrics = model.chat([{"role": "user", "content": args.prompt}],
                                 on_token=counter.feed)
    print(flush=True)
    if metrics.stopped:
        print_metrics("\nstopped")
    if metrics.cancelled:
        print_metrics("cancelled")
    counter.finish(metrics)
    report(metrics, sha256(answer), json=args.json, spec=spec, plan=plan)
    return 130 if metrics.stopped else 0


def report(metrics: Metrics, digest: str, json: bool = False, spec=None, plan=None) -> None:
    import json as _json
    mode = power_mode()
    if json:
        payload = {"metrics": metrics.to_dict(), "sha256": digest, "power_mode": mode,
                   "memory": memory_dict()}
        if spec is not None:
            payload["spec"] = spec.to_dict()
        if plan is not None:
            payload["plan"] = plan.to_dict()
        print(_json.dumps(payload, indent=2, default=str), file=sys.stderr)
        return
    print_metrics(memline())
    print_metrics(f"sha256:  {digest[:16]} ({mode})")