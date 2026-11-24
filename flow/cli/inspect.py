"""``flow inspect MODEL`` -- what a model is, from its file alone. Nothing is loaded."""

import json
import sys

from flow.inspect import inspect
from flow.util import human_bytes

WIDTH = 12


def add(sub, name):
    p = sub.add_parser(name, help="what a model is, from its file alone")
    p.add_argument("model", help="a path, or an alias from ~/.flow/config.toml")
    p.add_argument("--json", action="store_true", help="the same report, as data")
    return p


def run(args) -> int:
    try:
        spec = inspect(args.model)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(spec.to_dict(), indent=2, default=str))
    else:
        print_report(spec)
    return 0 if spec.supported else 1


def line(label: str, value) -> None:
    print(f"{label:>{WIDTH}}  {value}")


def print_report(spec) -> None:
    s, tok = spec.summary(), spec.tokenizer
    line("path", spec.path)
    line("files", ", ".join(p.name for p in spec.files))
    line("format", spec.format)
    line("architecture", spec.arch or "-")
    line("mlx-vlm", f"mlx_vlm.models.{spec.model_type}" if spec.model_type else "-")
    line("model", f"{s['layers']} layers, hidden {s['hidden']}, vocab {s['vocab']}, "
                  f"{s['experts']} experts x {s['experts_per_token']}/token, ctx {s['ctx']}")
    line("tokenizer", f"{tok.type}, vocab {tok.vocab_size}, chat template "
         f"{'yes' if tok.chat_template else 'no'}" if tok else "-")
    line("tensors", f"{len(spec.tensors)}: " + ", ".join(
        f"{c} x{n}" for c, n in spec.codec_histogram().items()))
    line("on disk", f"{human_bytes(spec.on_disk_bytes)} -- resident "
                    f"{human_bytes(spec.resident_bytes)}, streamable "
                    f"{human_bytes(spec.streamable_bytes)}")
    for note in spec.notes:
        label, _, value = note.partition(": ")
        line(label, value)
    line("supported", "yes" if spec.supported else "NO")
    for gap in spec.gaps:
        print(f"{'':>{WIDTH}}  - {gap}")
