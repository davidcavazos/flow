"""``~/.flow/config.toml``: the model aliases, and the settings ``flow run`` uses.

A name on the command line is a path, unless the config's ``[models]`` table names it.
"""

import os
import tomllib
from pathlib import Path

PATH = Path(os.environ.get("FLOW_CONFIG", "~/.flow/config.toml")).expanduser()


def file_for(path=None) -> Path:
    """The config file to read: the caller's, or this module's."""
    return Path(path).expanduser() if path else PATH

# the run settings, overridable per call; the budgets are in GB because that is how a box is quoted
DEFAULTS = {"memory_limit_gb": 16, "moe_cache_gb": 1.0, "ple_cache_gb": 0.0,
            "temperature": 0.0, "top_p": 1.0, "top_k": 1, "min_p": 0.0, "seed": 0,
            "ctx_size": 1024, "max_tokens": 265, "threads": 8, "min_slots": 16,
            # mlx-vlm's KV quantization: 8 bits for K and V; None keeps the cache at f16
            "kv_bits": 8, "kv_group_size": 64, "quantized_kv_start": 0,
            # turn-boundary checkpoints: in-memory entries, the minimum size, the disk tier
            "checkpoints": 5, "checkpoints_interval": 2048, "checkpoints_disk_gb": 0.0,
            "checkpoints_dir": "~/.flow/checkpoints/"}


def settings(path=None) -> dict:
    """The run settings: this file's top-level keys over the defaults."""
    return {**DEFAULTS, **{k: v for k, v in load(path).items() if not isinstance(v, dict)}}


def load(path=None) -> dict:
    """The config, or ``{}`` when there is no file."""
    p = file_for(path)
    if not p.exists():
        return {}
    with open(p, "rb") as f:
        return tomllib.load(f)


def models(path=None) -> dict:
    """The ``[models]`` table: ``{alias: {model_path: ...}}``. A per-model table overrides the
    top-level settings for that model."""
    return load(path).get("models", {})


def model_settings(name, path=None) -> dict:
    """The settings for one model: the top-level keys, then its own table over them."""
    entry = models(path).get(str(name), {})
    return {**settings(path), **{k: v for k, v in entry.items() if k != "model_path"}}


def resolve(name, path=None) -> Path:
    """A path, or an alias from the config."""
    entry = models(path).get(str(name))
    path = Path(entry["model_path"]).expanduser() if entry else Path(str(name)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist" + (f" (alias {name!r})" if entry else ""))
    return path
