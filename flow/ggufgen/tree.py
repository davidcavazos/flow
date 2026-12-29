"""Weightless mlx-vlm tree inspection for the generator.

The converter worker keeps flow out of its process. These functions import mlx-vlm directly and
build graph-only skeletons; no checkpoint weights are loaded.
"""

import importlib

_SECTIONS = ["text", "vision", "perceiver", "projector", "audio"]


def _paths(model):
    from mlx.utils import tree_flatten
    return {path: list(value.shape) for path, value in tree_flatten(model.parameters())}


def skeleton(config: dict, model_type: str) -> dict:
    """Return ``{parameter path: shape}`` for the target tree, or raise if it cannot be built."""
    mod = importlib.import_module(f"mlx_vlm.models.{model_type}")
    if hasattr(mod, "TextConfig") and hasattr(mod, "VisionConfig"):
        nested = {
            "model_type": model_type,
            "text_config": mod.TextConfig.from_dict(config.get("text_config") or config),
            "vision_config": mod.VisionConfig.from_dict(config.get("vision_config") or {}),
        }
    else:
        nested = {**config, "text_config": config, "vision_config": {}}
    built = mod.ModelConfig.from_dict(dict(nested))
    if hasattr(mod, "TextConfig"):
        model = mod.Model(built)
    else:
        from mlx_vlm.utils import update_module_configs
        model = mod.Model(update_module_configs(built, mod, dict(nested), _SECTIONS))
    return _paths(model)


def drafter(config: dict) -> dict:
    """Return the MTP drafter's ``{parameter path: shape}``, or ``{}`` when it has no MTP head."""
    from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter
    from mlx_vlm.utils import get_model_and_args

    splitter = get_mtp_splitter(source_config=config)
    if splitter is None:
        return {}
    text = splitter.read_text_config(config)
    draft = {
        "model_type": splitter.output_model_type,
        "text_config": text,
        "block_size": splitter.depth(text) + splitter.block_size_extra,
        "tie_word_embeddings": bool(text.get(
            "tie_word_embeddings", splitter.tie_word_embeddings_default)),
    }
    draft.update(splitter.extra_config(text))
    arch, _ = get_model_and_args(draft)
    return _paths(arch.Model(arch.ModelConfig.from_dict(draft)))
