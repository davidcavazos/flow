"""Expert streaming: mlx-vlm's own partition, patch and report, over flow's byte-range store.

mlx-vlm's path is ``plan()`` -> an on-disk repack -> ``ExpertStore`` -> ``patch_model``. The repack is
the one part flow cannot afford (a model big enough to need streaming would need a second copy on
disk), so this module keeps the other three and feeds them the file the model came from: mlx-vlm's
``plan()`` partitions the names, flow's store (:mod:`flow.runtime.store`) serves the byte ranges it names,
and mlx-vlm's ``patch_model`` swaps the switch layers. A GGUF's codecs are mlx-kquant's, so those
experts answer through flow's own leaves (:mod:`flow.runtime.leaves`); the patch path -- ``Switch``, below --
is mlx's affine experts, chunked to the arena because flow's store is arena-bounded and mlx-vlm's
``OffloadedSwitchGLU`` resolves a whole call's experts at once.

The two files mlx-vlm reads from the offload directory (``config.json``, ``offload_index.json``) are
handed to it by :func:`patch`, which is what the shim there is for: the partition and the per-path
quantization are built here, from the spec.
"""

import io
import json

import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_kquant.codec_geometry import CODEC_GEOMETRY
from mlx_vlm import moe_offload
from mlx_vlm.models.switch_layers import OffloadedSwitchGLU

from . import partition as streaming_plan


class Switch(OffloadedSwitchGLU):
    """mlx-vlm's offloaded switch layer, with the call chunked to the arena.

    mlx-vlm resolves a whole call's experts at once; flow's store is arena-bounded, and an
    unchunked prefill routes to more experts than the arena holds -- so the call is resolved in
    fits the arena can hold, each fit's rows evaluated before the next fit's reads overwrite the
    arena. The rule is ``StreamingSwitch.in_fits``'s; the kernels and the stacking are mlx-vlm's."""

    def __call__(self, x, indices) -> mx.array:
        lead, D = x.shape[:-1], x.shape[-1]
        K = indices.shape[-1]
        xf = x.reshape(-1, D)
        idx = np.asarray(indices).reshape(-1, K)
        N = xf.shape[0]
        out = mx.zeros((N, K, D), dtype=x.dtype)
        uniq = np.unique(idx)
        groups = self.store.by_layer.get(self.layer_id, {})
        arena = min((self.store.slots[g] for g in groups.values()), default=16)
        for start in range(0, len(uniq), arena):
            group = uniq[start:start + arena]
            selected = self.store.get_many(self.layer_id, group)
            tok, slot = np.where(np.isin(idx, group))
            local = mx.array(np.searchsorted(group, idx[tok, slot]), dtype=mx.uint32)
            d = self._apply_selected(xf[mx.array(tok)][:, None, :], group, local, selected)
            # the next fit's reads overwrite the arena, so this fit's rows have to be off the
            # buffer before they happen -- mlx would otherwise run every fit against the last's
            mx.eval(d)
            out = out.at[mx.array(tok), mx.array(slot)].add(d)
        return out.reshape(*lead, K, D)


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


def match(tree: list, target: str) -> str | None:
    """The tree path a spec target names -- the file's and the tree's spellings differ by a prefix."""
    return next((p for p in tree if p == target or p.endswith("." + target)
                 or target.endswith("." + p)), None)


def paths(model, spec, names) -> dict:
    """``{module path: codec}`` for the streamed tensors, spelled the way the model tree spells
    them -- the spec's names are the file's, and mlx-vlm keys its quantization on its own."""
    tree = [p for p, _ in tree_flatten(model.parameters())]
    out = {}
    for name in names:
        hit = match(tree, spec.tensors[name].target)
        if hit:
            # mlx-vlm keys its per-path quantization on the module, not the parameter
            out[hit[: -len(".weight")] if hit.endswith(".weight") else hit] = spec.tensors[name].dtype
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
        store.partition = streaming_plan.plan(store.names())
        moe_offload.patch_model(model, "", expert_cache_gb=None)
    finally:
        restore()
    return store


def setup(model, spec, names, budget, settings, leaves=None) -> object:
    """Stream one kind: build the store, then put it under the tree. mlx-kquant's codecs answer
    through flow's leaves, which call mlx-kquant's kernels; everything mlx itself knows (its own
    ``affine`` and the native dtypes) goes mlx-vlm's own way, through ``patch_model``."""
    from . import store as engine

    s = engine.build(spec, names, "expert", budget, settings)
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
        hit = match(tree, ref.target)
        if hit:
            out[hit] = (engine.group_of(ref.target)[0], ref.dtype, tuple(ref.shape), 0)
    return out
