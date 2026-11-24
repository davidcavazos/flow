"""``flow serve [MODEL | CONFIG]`` -- planned, not built."""

import sys


def add(sub, name):
    p = sub.add_parser(name, help="serve a model (planned)")
    p.add_argument("target", nargs="?", help="a model, or a config file")
    return p


def run(args) -> int:
    print("flow serve: planned, not built", file=sys.stderr)
    return 1
