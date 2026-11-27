"""The model tree, built mlx-vlm's own way: its registry, its config dataclasses, its module.

This is what mlx-vlm's ``load`` does for a checkpoint directory, step for step, so any architecture
mlx-vlm runs, flow runs. mlx allocates nothing here: every leaf is a graph node until it runs.

The config has to be NESTED under ``text_config`` -- fed flat, the wrapper dataclass finds an empty
one and silently uses its own defaults, which are another checkpoint's head counts.
"""

import importlib

from mlx_vlm.utils import update_module_configs


def build(model_type: str, config: dict, name: str = "") -> tuple:
    """``(module, config, model)`` -- the config that went in, so the caller sees what the tree saw.
    ``name`` is what the config carries as its model_type (the arch's spelling), which mlx-vlm's
    dataclass keeps even when the module it resolved is spelled differently."""
    mod = importlib.import_module(f"mlx_vlm.models.{model_type}")
    if hasattr(mod, "TextConfig") and hasattr(mod, "VisionConfig"):
        # a wrapper arch: the text config from the file, the vision tower left lazy (a GGUF carries
        # no vision weights), the nested spelling mlx-vlm's own load assembles
        nested = {"model_type": name or model_type,
                  "text_config": mod.TextConfig.from_dict(config.get("text_config") or config),
                  "vision_config": mod.VisionConfig.from_dict(config.get("vision_config") or {})}
        return mod, nested, mod.Model(mod.ModelConfig.from_dict(nested))
    nested = {**config, "text_config": config, "vision_config": {}}
    built = mod.ModelConfig.from_dict(dict(nested))
    return mod, nested, mod.Model(update_module_configs(
        built, mod, dict(nested), ["text", "vision", "perceiver", "projector", "audio"]))
