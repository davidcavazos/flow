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


def minimum_memory(spec) -> None:
    """What the store's caches cost at their floor, and the least a run can ask for -- the store's
    own plan, at a zero budget, so it is the same number the load-time guard uses."""
    if not spec.streamed:
        return
    from flow.formats.gguf.load import kinds as kinds_for
    from flow.store import minimum
    kinds, per = kinds_for(spec), {}
    for name, (slots, per_slot) in minimum({n: spec.tensors[n] for n in spec.streamed},
                                           int(spec.summary()["experts_per_token"] or 1)).items():
        per[kinds[name]] = per.get(kinds[name], 0) + slots * per_slot
    total = sum(per.values())
    parts = " + ".join(f"{k} {human_bytes(v)}" for k, v in sorted(per.items()))
    if total:
        line("store caches", f"minimum {human_bytes(total)} -- {parts}")
    line("min memory", f"{human_bytes(spec.resident_bytes + total)} -- resident "
         f"{human_bytes(spec.resident_bytes)} + {parts}")


def kv_lines(spec) -> None:
    """What the cache costs, from the config: per token at each dtype pair worth quoting, the
    constant the hybrid layers hold, and the whole context at the model's own length. The per-token
    number counts the per-token layers only -- a gated-delta-net layer's state is the constant."""
    if not spec.kv_layers():
        return
    heads, head = spec.kv_shape()
    line("kv/token", " | ".join(f"{k}/{v} {human_bytes(spec.kv_bytes_per_token(k, v))}"
                                for k, v in spec.KV_COMBOS)
         + f" -- {spec.kv_layers()} per-token layers, {heads} kv heads x {head}")
    state = spec.kv_state_bytes()
    if state:
        line("kv state", f"{human_bytes(state)} f32 -- the hybrid layers, not per token")
    ctx = spec.summary()["ctx"]
    if ctx:
        line(f"kv @ {ctx}", " | ".join(
            f"{k}/{v} {human_bytes(spec.kv_bytes_per_token(k, v) * ctx + state)}"
            for k, v in spec.KV_COMBOS))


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
    kv_lines(spec)
    minimum_memory(spec)
    for note in spec.notes:
        label, _, value = note.partition(": ")
        line(label, value)
    line("supported", "yes" if spec.supported else "NO")
    for gap in spec.gaps:
        print(f"{'':>{WIDTH}}  - {gap}")
