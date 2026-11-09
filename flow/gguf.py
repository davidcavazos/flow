"""GGUF checkpoints: tensors, codecs and metadata, via mlx-kquant."""

from mlx_kquant import load_gguf

__all__ = ["load_gguf", "logical_dims", "pyval", "scales_for"]


def pyval(value):
    """Plain python for a value the GGUF loader hands back as a numpy scalar -
    MLX bindings will not take numpy types for scalar arguments."""
    return value.item() if hasattr(value, "item") else value


def logical_dims(shapes: dict, name: str) -> tuple:
    """Logical ``[out, in]`` for a tensor. GGUF stores shapes innermost-first."""
    return tuple(pyval(d) for d in reversed(shapes[name]))


def scales_for(arrays: dict, name: str):
    """The mlx-kquant placeholder scales array that pairs with a weight."""
    return arrays[f"{name.rsplit('.', 1)[0]}.scales"]
