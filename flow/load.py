"""``load(spec) -> Model``: the same dispatch as inspect, and it raises if the spec is not
supported. Everything past here has a ModelSpec and never asks which format it came from.

The memory limit is set here rather than in the plugins because it has to be in place before anything
allocates, and the dispatch is the last point every load passes through.
"""

import mlx.core as mx

from .formats import PLUGINS
from .model import Model


class Unsupported(ValueError):
    pass


def load(spec, options: dict | None = None) -> Model:
    """``options`` are the caller's -- the budgets, the limit -- never the file's."""
    if not spec.supported:
        raise Unsupported(f"{spec.path} is not supported: "
                          + "; ".join(spec.gaps or ["no reason given"]))
    if options and options.get("memory_limit_gb"):
        mx.set_memory_limit(int(options["memory_limit_gb"] * 1e9))
    return PLUGINS[spec.format].load(spec, options)
