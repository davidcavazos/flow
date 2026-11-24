"""``~/.flow/config.toml``: the model aliases, and the settings ``flow run`` uses.

A name on the command line is a path, unless the config's ``[models]`` table names it.
"""

import os
import tomllib
from pathlib import Path

PATH = Path(os.environ.get("FLOW_CONFIG", "~/.flow/config.toml")).expanduser()


def load() -> dict:
    """The config, or ``{}`` when there is no file."""
    if not PATH.exists():
        return {}
    with open(PATH, "rb") as f:
        return tomllib.load(f)


def models() -> dict:
    """The ``[models]`` table: ``{alias: {model_path: ...}}``."""
    return load().get("models", {})


def resolve(name) -> Path:
    """A path, or an alias from the config."""
    entry = models().get(str(name))
    path = Path(entry["model_path"]).expanduser() if entry else Path(str(name)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist" + (f" (alias {name!r})" if entry else ""))
    return path
