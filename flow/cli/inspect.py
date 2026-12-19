"""``flow inspect MODEL`` -- what a model is, from its file alone. Nothing is loaded."""

import json
import sys

from flow.inspect import inspect


def add(sub, name):
    p = sub.add_parser(name, help="what a model is, from its file alone")
    p.add_argument("model", help="a path, or an alias from ~/.flow/config.toml")
    p.add_argument("--json", action="store_true", help="the same report, as data")
    return p


def run(args) -> int:
    try:
        spec = inspect(args.model)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(spec.to_dict(), indent=2, default=str))
    else:
        print(spec)
    return 0 if spec.supported else 1