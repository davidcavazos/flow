"""Load an MLX checkpoint: mlx-vlm's own loader, on the config and names the file already gave.

A checkpoint with routed experts is loaded in two parts: mlx-vlm's loader for what stays resident,
and the store for the experts, which reads them as byte ranges off the shard files -- the same
ranges mlx-vlm's own ``ExpertStore`` mmaps, without the repack step. A checkpoint with no experts is
the ordinary case and goes through mlx-vlm whole.
"""

import mlx.core as mx
import mlx_vlm

from flow.runtime import leaves, mtp, stream, tree
from flow.engine import Model
from flow.tokenizer import Processor


def load(spec, options: dict | None = None) -> Model:
    options = options or {}
    # mlx-vlm's own loader reads the on-disk config, so it cannot build the alias the MTP drafter's
    # compatibility check wants -- a run that will draft goes through flow's tree build instead
    if (not spec.stream_kinds or options.get("no_stream")) and not mtp.retargets(spec, options):
        model, _processor = mlx_vlm.utils.load(str(spec.path))
        return _with_drafter(Model(spec=spec, model=model, tokenizer=Processor(spec.tokenizer)),
                             spec, options)

    module, _config, model = tree.build(spec.model_type, mtp.target_config(spec, options), spec.arch)
    sources = {file.name: mx.load(str(file)) for file in spec.files}
    flat = {name: array for file in sources.values() for name, array in file.items()}
    # only the names the stores own are left out; a kind whose budget covers its whole set stays
    # resident and loads through the ordinary path
    streamed = set(stream.streaming(spec, options)) if not options.get("no_stream") else set()
    resident = {n: a for n, a in flat.items() if n not in streamed}
    # mlx-vlm's load sanitizes before installing -- the model's sanitize stacks the routed experts
    # into their fused modules, offsets the zero-centred norms, and drops the MTP block; skipping it
    # leaves the experts at init. The streamed experts are not here to be stacked: the store owns them
    resident = mlx_vlm.utils.sanitize_weights(model, resident)
    # lazy: the tree's streamed modules hold random-init graph nodes -- the store's leaves replace
    # them before any call -- and evaluating the model would materialize them (tens of GB)
    mlx_vlm.utils.load_model_weights(model, spec.config, resident, str(spec.path), strict=False,
                                     lazy=True)
    stores = stream.setup(model, spec, options, leaves)
    return _with_drafter(Model(spec=spec, model=model, tokenizer=Processor(spec.tokenizer),
                               stores=stores, keep=(sources,)), spec, options)


def _with_drafter(model: Model, spec, options: dict) -> Model:
    """The MTP drafter, when the flag resolves to one -- mlx-vlm's splitter reads it off the disk."""
    loaded = mtp.load(spec, options)
    if not loaded:
        return model
    drafter, kind, keep = loaded
    model.drafter, model.drafter_kind, model.drafter_keep = drafter, kind, keep
    return model
