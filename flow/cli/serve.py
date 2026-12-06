"""``flow serve [MODEL | CONFIG]`` -- an OpenAI-compatible endpoint.

The target is a config file or a model; with no target it is ``~/.flow/config.toml``, and that file
must name at least one model. Every flag beats the config, which beats the defaults; the config the
flags beat is the one passed as the argument, or the default one.
"""

import os
import sys

from flow import config
from flow.util import human_bytes, say

from . import render

FLAGS = config.KNOBS       # the flags that override the config, which overrides the defaults


def add(sub, name):
    p = sub.add_parser(name, help="serve models over an OpenAI-compatible API")
    p.add_argument("target", nargs="?",
                   help="a config file or a model -- default ~/.flow/config.toml")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    config.add_flags(p)
    p.add_argument("--temp", dest="temperature", type=float, default=None,
                   help="sampling temperature (0 = greedy)")   # the old name still works
    p.add_argument("--plan", action="store_true",
                   help="print what each model would cost, then serve")
    return p


def run(args) -> int:
    render.install()
    models, limit = resolve(args)
    if isinstance(models, str):
        print(models, file=sys.stderr)
        return 1
    from flow.serve import app_for
    import uvicorn
    if args.plan:
        plan(models, limit, args)
    say(f"ready on http://{args.host}:{args.port}/v1")
    say(f"models: {', '.join(models)}")
    try:
        uvicorn.run(app_for(models, limit), host=args.host, port=args.port,
                    log_level=os.environ.get("FLOW_LOG_LEVEL", "warning"))
    except KeyboardInterrupt:
        say("exit   interrupted")
        return 130
    say("exit   stopped")
    return 0


def resolve(args):
    """``({name: settings}, limit_bytes)`` -- the config under the command line, the command line
    under nothing. A model target serves one model; a config target (or none) serves its table."""
    override = config.typed(args)
    target = str(args.target) if args.target else None

    path = None
    if target and not target.endswith(".toml") and not config.PATH.exists():
        path = target                                   # a path, no config to read
    elif target and target.endswith(".toml"):
        path = target
    elif not target:
        path = str(config.PATH) if config.PATH.exists() else None
        if path is None:
            return ("no config: pass a config file or a model, or write ~/.flow/config.toml "
                    "with a [models] table"), 0
    table = config.models(path)
    if not table:
        return f"{path} has no [models] table -- serve needs at least one model", 0
    names = [target] if (target and not target.endswith(".toml")) else sorted(table)

    models = {}
    for name in names:
        settings = {**config.model_settings(name, path),
                    "model_path": str(config.resolve(name, path))}
        settings.update(override)
        models[name] = settings
    limit = int(next(iter(models.values()))["memory_limit_gb"] * 1e9)   # the server's, not a model's
    return models, limit


def plan(models: dict, limit: int, args) -> None:
    """What will be served and what each model costs, from the file alone -- the same numbers the
    server decides with, printed before it starts."""
    from flow.inspect import inspect as inspect_model
    from flow.serve import Manager
    print(f"serve  http://{args.host}:{args.port}/v1 -- {len(models)} models, "
          f"limit {'none' if not limit else f'{limit / 1e9:.0f} GB'}", file=sys.stderr)
    manager = Manager(models, limit)
    for name, settings in models.items():
        spec = inspect_model(settings["model_path"])
        cost = manager.cost(name, spec, settings)
        parts = " + ".join(f"{k} {human_bytes(cost[k])}" for k in ("weights", "arenas", "kv"))
        print(f"       {name:22} {settings['model_path']} -- {parts} "
              f"= {human_bytes(cost['total'])}, ctx {settings['ctx_size']}, "
              f"kv {spec.kv_dtype(settings.get('kv_bits'))}", file=sys.stderr)
    first = next(iter(models.values()))
    disk = first["checkpoints_disk_gb"]
    shared = first["checkpoints_system_prompt"]
    tier = "off" if not disk and not shared else f"{disk:.0f} GB" if disk \
        else "shared checkpoint only"
    print(f"       checkpoints      {first['checkpoints']} entries, every "
          f"{first['batch_size']} tok, disk {tier} at {first['checkpoints_dir']}",
          file=sys.stderr)
