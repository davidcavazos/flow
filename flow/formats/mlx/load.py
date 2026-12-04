"""Load an MLX checkpoint: mlx-vlm's own loader, on the config and names the file already gave.

A checkpoint with routed experts is loaded in two parts: mlx-vlm's loader for what stays resident,
and the store for the experts, which reads them as byte ranges off the shard files -- the same
ranges mlx-vlm's own ``ExpertStore`` mmaps, without the repack step. A checkpoint with no experts is
the ordinary case and goes through mlx-vlm whole.
"""

import mlx.core as mx
import mlx_vlm

from flow import stream, tree
from flow.model import Model
from flow.tokenizer import Processor


def load(spec, options: dict | None = None) -> Model:
    options = options or {}
    if not spec.stream_kinds or options.get("no_stream"):
        model, _processor = mlx_vlm.utils.load(str(spec.path))
        return Model(spec=spec, model=model, tokenizer=Processor(spec.tokenizer))

    module, _config, model = tree.build(spec.model_type, spec.config, spec.arch)
    sources = {file.name: mx.load(str(file)) for file in spec.files}
    flat = {name: array for file in sources.values() for name, array in file.items()}
    streamed = set(spec.stream_kinds)
    mlx_vlm.utils.load_model_weights(
        model, spec.config, {n: a for n, a in flat.items() if n not in streamed},
        str(spec.path), strict=False)
    stores = stream.setup(model, spec, options)
    return Model(spec=spec, model=model, tokenizer=Processor(spec.tokenizer), stores=stores,
                 keep=(sources,))
