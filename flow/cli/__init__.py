"""The commands. One module per command; this file is the parser and the dispatch."""

import argparse

from flow import __version__
from . import generate_gguf_arch as gen_command
from . import inspect as inspect_command
from . import run as run_command, serve as serve_command

COMMANDS = {"generate-gguf-arch": gen_command, "inspect": inspect_command,
            "run": run_command, "serve": serve_command}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="flow", description="Streaming AI inference engine.")
    ap.add_argument("--version", action="version", version=f"flow {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)
    for name, command in COMMANDS.items():
        command.add(sub, name)
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    return COMMANDS[args.command].run(args)
