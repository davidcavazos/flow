"""Load an MLX checkpoint: mlx-vlm's own loader, on the config and names the file already gave.

The whole checkpoint is resident -- a safetensors file has no byte ranges to stream from the way a
GGUF does -- so the budgets have nothing to say here.
"""

import mlx_vlm

from flow.model import Model


def load(spec, options: dict | None = None) -> Model:
    if options and options.get("memory_limit_gb"):
        import mlx.core as mx
        mx.set_memory_limit(int(options["memory_limit_gb"] * 1e9))
    model, processor = mlx_vlm.utils.load(str(spec.path))
    return Model(spec=spec, model=model, tokenizer=processor)
