"""Expert streaming: mlx-vlm's own partition, patch and report, over flow's byte-range store.

mlx-vlm's path is ``plan()`` -> an on-disk repack -> ``ExpertStore`` -> ``patch_model``. The repack is
the one part flow cannot afford (a model big enough to need streaming would need a second copy on
disk), so this module keeps the other three and feeds them the file the model came from: mlx-vlm's
``plan()`` partitions the names, flow's store (:mod:`flow.store`) serves the byte ranges it names,
and mlx-vlm's ``patch_model`` swaps the switch layers -- through its own ``OffloadedSwitchGLU``, with
one addition: a GGUF's codecs are mlx-kquant's, not mlx's, so :meth:`Switch._proj` routes those to
mlx-kquant's kernel and leaves everything mlx knows to mlx.

The two files mlx-vlm reads from the offload directory (``config.json``, ``offload_index.json``) are
handed to it by :func:`patch`, which is what the shim there is for: the partition and the per-path
quantization are built here, from the spec.
"""

import io
import json

import mlx_kquant as kq
from mlx.utils import tree_flatten
from mlx_kquant.codec_geometry import CODEC_GEOMETRY
from mlx_vlm import moe_offload
from mlx_vlm.models.switch_layers import OffloadedSwitchGLU


def plan(names) -> dict:
    """The tree names' partition: resident vs the routed experts per layer, plus the n-gram table's
    shards -- :mod:`flow.plan`, the one place both kinds are planned."""
    from . import plan as _plan
    return _plan.plan(names)


class Switch(OffloadedSwitchGLU):
    """mlx-vlm's offloaded switch layer, with the ggml codecs routed to mlx-kquant.

    mlx's quantized matmul knows mlx's modes; a GGUF codec is mlx-kquant's, and the codec arrives in
    the quant triple's mode slot (mlx-kquant's own convention). Anything else is mlx-vlm's path."""

    def _proj(self, xr, w, scales, biases, quant):
        _gs, _bits, mode = quant
        if mode not in CODEC_GEOMETRY:
            return super()._proj(xr, w, scales, biases, quant)
        y = kq.quantized_matmul(xr, w, scales, mode, transpose=True)
        return y if biases is None else y + biases.astype(y.dtype)


def quantization(codecs: dict, config: dict | None = None) -> dict:
    """The config mlx-vlm would have read off ``config.json``, with each streamed tensor's codec
    spelled out per path -- the mechanism mlx-vlm's own per-path quantization resolution uses."""
    block = dict((config or {}).get("quantization")
                 or (config or {}).get("quantization_config") or {})
    for path, codec in codecs.items():
        if codec not in CODEC_GEOMETRY:
            continue
        gs, bits, _bytes_per_block, _weights_per_block = CODEC_GEOMETRY[codec]
        # mlx-vlm looks a path up as the module tree spells it, and as the same path without the
        # ``language_model.`` wrapper prefix -- so every spelling that names this layer lands here.
        tail = path[path.index("layers."):] if "layers." in path else path
        for key in dict.fromkeys((path, tail)):
            block[key] = {"group_size": gs, "bits": bits, "mode": codec}
    return {"quantization": block}


def store(spec, names, kind: str, budget: int, top_k: int, settings: dict) -> object:
    """One store, one budget: the groups the spec's byte ranges make, at the budget the caller gave
    this kind. The clamp already happened (in :mod:`flow.stream`), so what it says is what it gets."""
    from . import store as engine        # the engine, not this module

    groups = engine.groups_of(spec, names, kind)
    return engine.Store(groups, {g: budget for g in groups}, top_k,
                        min_slots=int(settings.get("min_slots", 16)),
                        threads=int(settings.get("threads", 8)),
                        nocache=bool(settings.get("store_nocache")),
                        coalesce=bool(settings.get("coalesce_reads")))


def paths(model, spec, names) -> dict:
    """``{module path: codec}`` for the streamed tensors, spelled the way the model tree spells
    them -- the spec's names are the file's, and mlx-vlm keys its quantization on its own."""
    tree = [p for p, _ in tree_flatten(model.parameters())]
    out = {}
    for name in names:
        target = spec.tensors[name].target
        match = next((p for p in tree if p == target or p.endswith("." + target)
                      or target.endswith("." + p)), None)
        if match:
            # mlx-vlm keys its per-path quantization on the module, not the parameter
            out[match[: -len(".weight")] if match.endswith(".weight") else match] = \
                spec.tensors[name].dtype
    return out


def patch(model, store, config: dict) -> object:
    """Run mlx-vlm's own ``patch_model``, with flow's store and the codec-aware leaf in place of the
    ones it builds itself. The visit, the expert-count and activation checks and the per-path quant
    resolution are mlx-vlm's; the two files it reads from the offload dir come from ``config``."""
    import mlx_vlm.models.switch_layers as switch_layers

    real = (moe_offload.ExpertStore, switch_layers.OffloadedSwitchGLU)

    def restore():
        moe_offload.ExpertStore, switch_layers.OffloadedSwitchGLU = real
        moe_offload.__dict__.pop("open", None)

    moe_offload.ExpertStore = lambda *a, **k: store
    moe_offload.open = lambda path: io.StringIO(json.dumps(config))     # the dir has no config.json
    switch_layers.OffloadedSwitchGLU = Switch
    try:
        # the budget is the store's, and the partition is the one handed in with it
        store.partition = plan(store.names())
        moe_offload.patch_model(model, "", expert_cache_gb=None)
    finally:
        restore()
    return store


def setup(model, spec, names, budget, settings, leaves=None) -> object:
    """Stream one kind: build the store, then put it under the tree. mlx-kquant's codecs answer
    through flow's leaves, which call mlx-kquant's kernels; everything mlx itself knows (its own
    ``affine`` and the native dtypes) goes mlx-vlm's own way, through ``patch_model``."""
    s = store(spec, names, "expert", budget, spec.top_k(), settings)
    codecs = paths(model, spec, names)
    if any(c in CODEC_GEOMETRY for c in codecs.values()):
        leaves.install(model, swaps(model, spec, names), s)
    else:
        patch(model, s, quantization(codecs, spec.config))
    s.wire()
    return s


def swaps(model, spec, names) -> dict:
    """``{module path: (group, codec, shape, row offset)}`` for the leaves to swap -- the swaps key on
    the tree's names and carry the *group*, which is what the store's arenas are keyed by."""
    from . import store as engine

    tree = [p for p, _ in tree_flatten(model.parameters())]
    out = {}
    for name in names:
        ref = spec.tensors[name]
        match = next((p for p in tree if p == ref.target or p.endswith("." + ref.target)
                      or ref.target.endswith("." + p)), None)
        if match:
            out[match] = (engine.group_of(ref.target)[0], ref.dtype, tuple(ref.shape), 0)
    return out
