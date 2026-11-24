"""``flow run MODEL PROMPT`` -- inspect, load, run one prompt. Not built yet."""

import sys


def add(sub, name):
    p = sub.add_parser(name, help="run one prompt (not built yet)")
    p.add_argument("model", help="a path, or an alias from ~/.flow/config.toml")
    p.add_argument("prompt", nargs="?", default="Tell me a short story")
    return p


def run(args) -> int:
    print("flow run: not built yet -- tools/flow-poc.py runs this path", file=sys.stderr)
    return 1
