"""``load(spec) -> Model``: the same dispatch as inspect, and it raises if the spec is not
supported. Everything past here has a ModelSpec and never asks which format it came from."""

from .formats import PLUGINS
from .model import Model


class Unsupported(ValueError):
    pass


def load(spec, options: dict | None = None) -> Model:
    """``options`` are the caller's -- the budgets, the limit -- never the file's."""
    if not spec.supported:
        raise Unsupported(f"{spec.path} is not supported: "
                          + "; ".join(spec.gaps or ["no reason given"]))
    return PLUGINS[spec.format].load(spec, options)
