"""The MLX MTP drafter: mlx-vlm's own splitter, off the checkpoint directory.

The checkpoint's ``mtp.*`` tensors are already in mlx-vlm's spelling and already quantized the way
the file quantizes them, so the splitter does the whole job -- selection, rename, quantization and
the build -- and flow adds nothing to it.
"""

from flow.runtime import mtp


def load(spec, settings, arrays=None, codecs=None):
    """``(drafter, kind, keep)`` -- the splitter loads and builds in one pass. Resolution goes
    through :func:`flow.runtime.mtp.splitter_for`, which knows a production model_type's aliases;
    the raw registry lookup would not find qwen4_moe."""
    splitter = mtp.splitter_for(spec)
    if splitter is None:
        return None
    return splitter.load(spec.path, source_config=spec.config), mtp.kind_for(spec), None