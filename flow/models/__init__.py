"""Architecture registry: GGUF architecture name -> model module.

Each module exposes ``args_from_metadata(metadata)``, ``Model`` and the tensor
names it uses. Add a module, add a line here, and the loader picks it up.
"""

from . import llama, qwen35

MODELS = {"llama": llama, "qwen35": qwen35}
