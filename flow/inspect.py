"""``inspect(model) -> ModelSpec``: dispatch to the format's plugin, then verify the spec against
mlx-vlm -- the module it would build and the tokenizer it would use. Nothing is loaded."""

from mlx_vlm.utils import get_model_and_args

from .config import resolve
from .formats import plugin_for
from .model import ModelSpec

# what mlx-vlm raises when it cannot name a module for a config
ERRORS = (ValueError, KeyError, ImportError, NotImplementedError, TypeError, AttributeError)


def inspect(model) -> ModelSpec:
    path = resolve(model)
    plugin = plugin_for(path)
    spec = plugin.inspect(path)
    verify_tokenizer(spec, plugin)
    verify_module(spec)
    spec.supported = not spec.gaps
    return spec


def verify_tokenizer(spec: ModelSpec, plugin) -> None:
    try:
        spec.tokenizer = plugin.build_tokenizer(spec)
    except Exception as e:
        spec.gaps.append(f"tokenizer: {type(e).__name__}: {e}")


def verify_module(spec: ModelSpec) -> None:
    """Ask mlx-vlm to name a module for this config -- its own resolution, its own answer. What the
    architecture's module says the canonical checkpoint would have named is tried first, then the
    model_type this config carries."""
    if not spec.config:
        return                                  # the plugin already named the gap
    failure = None
    for model_type in dict.fromkeys(t for t in [spec.model_type, spec.config.get("model_type")] if t):
        try:
            _module, resolved = get_model_and_args(config={**spec.config, "model_type": model_type})
        except ERRORS as e:
            failure = f"mlx-vlm cannot build {model_type!r}: {type(e).__name__}: {e}"
            continue
        spec.model_type = resolved
        if resolved != model_type:
            spec.notes.append(f"mlx-vlm module: {model_type} -> {resolved}")
        return
    spec.gaps.append(failure)
