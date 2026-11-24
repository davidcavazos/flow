"""Load an MLX checkpoint: mlx-vlm's own loader, on the config and names the file already gave."""

import mlx_vlm

from flow.model import Model


def load(spec) -> Model:
    model, processor = mlx_vlm.utils.load(str(spec.path))
    return Model(spec=spec, model=model, tokenizer=processor)
