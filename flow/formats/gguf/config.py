"""The config a GGUF describes: transformers' torch-free builders where it has one, flow's builder
in ``models/<arch>.py`` where it does not, and a gap where neither does.

Keys the file physically cannot state (a file carries a rope theta, never a rope type) are filled at
HF's own defaults, never overwriting what the file says.
"""

from transformers import AutoConfig
from transformers.integrations.gguf.gguf_config_mapping import GGUF_CONFIG_ARCHS

from . import models

DEFAULTS = {"rope_parameters": {"rope_type": "default"}}


def build(arch: str, metadata: dict, names: tuple) -> tuple[dict, str, list]:
    """``(config, source, gaps)`` -- source names who built it, gaps name what is missing."""
    module = models.get(arch)
    if module and hasattr(module, "build_config"):
        config, source = module.build_config(metadata, names), f"flow's builder ({arch})"
    elif arch in GGUF_CONFIG_ARCHS:
        config, source = GGUF_CONFIG_ARCHS[arch](metadata, names), "transformers' builder"
    else:
        return {}, "none", [f"no torch-free config builder for {arch!r}: add build_config() to "
                            f"flow/formats/gguf/models/{arch}.py"]
    for key, defaults in DEFAULTS.items():
        if isinstance(config.get(key), dict):
            config[key].setdefault("rope_type", "default")
    # the arch's own defaults, with the file's keys on top -- what HF's dataclasses would hold
    config = {**AutoConfig.for_model(config.get("model_type", "")).to_dict(), **config}
    if module and hasattr(module, "fix_config"):
        config, source = module.fix_config(config), source + " + flow's fix"
    return config, source, []
