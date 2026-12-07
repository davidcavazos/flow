"""``inspect(model) -> ModelSpec``: dispatch to the format's plugin, then verify the spec against
mlx-vlm -- the module it would build and the tokenizer it would use. Nothing is loaded."""

from mlx_vlm.utils import get_model_and_args

from .formats import plugin_for
from .settings import model_path
from .spec import ModelSpec
from .runtime import stream

# what mlx-vlm raises when it cannot name a module for a config
ERRORS = (ValueError, KeyError, ImportError, NotImplementedError, TypeError, AttributeError)


def inspect(model) -> ModelSpec:
    path = model_path(model)
    plugin = plugin_for(path)
    spec = plugin.inspect(path)
    sizes(spec)
    verify_tokenizer(spec, plugin)
    verify_module(spec)
    spec.supported = not spec.gaps
    return spec


def sizes(spec: ModelSpec) -> ModelSpec:
    """The streamable set and what is left when it is not in memory -- the plugin names the first,
    the budget decides the second, and every number a run quotes comes from here. The MTP block
    streams nowhere: the drafter owns those tensors, so they count as resident."""
    if spec.mtp.get("names"):
        mtp = set(spec.mtp["names"])
        spec.stream_kinds = {n: k for n, k in spec.stream_kinds.items() if n not in mtp}
    spec.streamed = sorted(spec.stream_kinds)
    spec.streamable_bytes = sum(spec.tensors[n].nbytes for n in spec.streamed)
    spec.resident_bytes = spec.on_disk_bytes - spec.streamable_bytes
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
