"""``~/.flow/config.toml``: the model aliases, and the settings ``flow run`` uses.

A name on the command line is a path, unless the config's ``[models]`` table names it.
"""

import os
import tomllib
from pathlib import Path

PATH = Path(os.environ.get("FLOW_CONFIG", "~/.flow/config.toml")).expanduser()

# the run settings, overridable per call; the budgets are in GB because that is how a box is quoted
DEFAULTS = {"memory_limit_gb": 16, "moe_cache_gb": 1.0, "ple_cache_gb": 0.0,
            "temperature": 0.0, "top_p": 1.0, "top_k": 1, "min_p": 0.0, "seed": 0,
            "ctx_size": 1024, "max_tokens": 265, "threads": 8, "min_slots": 16}


def settings() -> dict:
    """The run settings: this file's top-level keys over the defaults."""
    return {**DEFAULTS, **{k: v for k, v in load().items() if not isinstance(v, dict)}}


def load() -> dict:
    """The config, or ``{}`` when there is no file."""
    if not PATH.exists():
        return {}
    with open(PATH, "rb") as f:
        return tomllib.load(f)


def models() -> dict:
    """The ``[models]`` table: ``{alias: {model_path: ...}}``. A per-model table overrides the
    top-level settings for that model."""
    return load().get("models", {})


def model_settings(name) -> dict:
    """The settings for one model: the top-level keys, then its own table over them."""
    entry = models().get(str(name), {})
    return {**settings(), **{k: v for k, v in entry.items() if k != "model_path"}}


def resolve(name) -> Path:
    """A path, or an alias from the config."""
    entry = models().get(str(name))
    path = Path(entry["model_path"]).expanduser() if entry else Path(str(name)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist" + (f" (alias {name!r})" if entry else ""))
    return path
