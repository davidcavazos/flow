"""``flow serve [MODEL | CONFIG]`` -- an OpenAI-compatible endpoint.

The target is a config file or a model; with no target it is ``~/.flow/config.toml``, and that file
must name at least one model. Every flag beats the config, which beats the defaults; the config the
flags beat is the one passed as the argument, or the default one.
"""

import os
import sys
from dataclasses import replace

from flow import log
from flow.server.manager import Entry
from flow.settings import CONFIG_PATH, add_flags, model_path, models, resolve, typed
from flow.util import say


def add(sub, name):
    p = sub.add_parser(name, help="serve models over an OpenAI-compatible API")
    p.add_argument("target", nargs="?",
                   help="a config file or a model -- default ~/.flow/config.toml")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8042)
    add_flags(p)
    p.add_argument("--plan", action="store_true",
                   help="print what each model would cost, then serve")
    return p


def run(args) -> int:
    models, limit, config_path = resolve_models(args)
    if isinstance(models, str):
        print(models, file=sys.stderr)
        return 1
    # the level is global for the server: the command line over the config's top level
    settings = resolve(request=typed(args), config_path=config_path)
    log.set_level(settings.logging_level)
    from flow import engine
    engine.set_detail(settings.metrics)
    from flow.server.app import app_for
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


def resolve_models(args):
    """``({name: Entry}, limit_bytes, config_path)`` -- the config under the command line, the
    command line under nothing. A model target serves one model; a config target (or none) serves
    its table. The config path comes back so the caller can resolve global settings (the log level)
    against the same file.

    ``memory_limit_gb`` is the server's number -- one for every model it serves -- and a model's own
    room is its ``memory_budget_gb``, capped at that limit."""
    override = typed(args)
    target = str(args.target) if args.target else None
    # a .toml target is the config to read; anything else is a model, served on its own against the
    # default config for its settings (and against nothing at all when there is no such file)
    path = target if target and target.endswith(".toml") else None
    if not target:
        path = str(CONFIG_PATH) if CONFIG_PATH.exists() else None
        if path is None:
            return ("no config: pass a config file or a model, or write ~/.flow/config.toml "
                    "with a [models] table"), 0, None
    names = [target] if target else sorted(models(path))
    if not names:
        return f"{path} has no [models] table -- serve needs at least one model", 0, path

    limit_gb = resolve(request=override, config_path=path).memory_limit_gb
    entries = {}
    for name in names:
        try:
            where = model_path(name, path)
        except FileNotFoundError as e:
            log.warning(str(e))            # one alias with no file does not take the server down
            continue
        settings = resolve(request=override, config_path=path, model=name)
        entries[name] = Entry(name, where, replace(settings, memory_limit_gb=limit_gb))
    if not entries:
        return "no model to serve -- every name has no file behind it", 0, path
    return entries, int(limit_gb * 1e9) if limit_gb else None, path


def plan(models, limit, args) -> None:
    """What will be served and what each model costs, from the file alone -- the same numbers the
    server decides with, printed before it starts."""
    from flow.runtime import stream
    from flow.server.manager import Manager
    from flow.util import human_bytes
    print(f"serve  http://{args.host}:{args.port}/v1 -- {len(models)} models, "
          f"limit {'none' if not limit else f'{limit / 1e9:.0f} GB'}", file=sys.stderr)
    manager = Manager(models, limit)
    for name, entry in models.items():
        spec = manager.spec_of(entry)
        p = spec.plan(entry.settings)
        if not p.fits:
            print(f"       {name:22} {entry.path} -- {p.reason}", file=sys.stderr)
            continue
        cost = p.cost
        parts = " + ".join(f"{k} {human_bytes(cost[k])}"
                           for k in ("weights", "arenas", "kv", "prefill"))
        print(f"       {name:22} {entry.path} -- {parts} = {human_bytes(cost['total'])}, "
              f"ctx {p.context_size} of max {p.max_context}, "
              f"kv {stream.kv_dtype(spec, entry.settings.to_dict())}", file=sys.stderr)
    first = next(iter(models.values())).settings
    disk, shared = first.checkpoints_disk_gb, first.checkpoints_system_prompt
    tier = "off" if not disk and not shared else f"{disk:.0f} GB" if disk \
        else "shared checkpoint only"
    print(f"       checkpoints      {first.checkpoints} entries, every "
          f"{first.checkpoints_interval} tok, disk {tier} at {first.checkpoints_dir}", file=sys.stderr)