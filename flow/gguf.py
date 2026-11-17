"""GGUF checkpoints: tensors, codecs, metadata and byte ranges, via mlx-kquant."""

from gguf import GGUFReader

from mlx_kquant import load_gguf

__all__ = ["load_gguf", "logical_dims", "pyval", "scales_for", "tensor_offsets"]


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


def tensor_offsets(path):
    """``{name: (absolute_offset, nbytes)}`` for every tensor in the file, from the
    header and the tensor-info section alone -- no data is read, and gguf-py's own
    data views are a lazy memmap, so a 14 GB checkpoint costs its header here.

    This is what a byte-range reader needs, and GGUF gives us the ranges for free:
    experts are stored stacked (innermost-first), so one expert of a stacked tensor
    is a contiguous slice of the file. Sizes are the codec's -- a K-quant tensor's
    ``n_bytes`` is wire bytes, not a logical element count.

    gguf-py's ``ReaderTensor.data_offset`` is ``data_start + the tensor's own
    offset``, i.e. already absolute (``GGUFReader.data_offset`` is the same
    ``data_start``) -- adding it twice reads the wrong bytes and every byte-range
    read lands in a neighbour's data. Check against ``t.data`` when in doubt.

    ``load_gguf(path, skip=[...])`` deliberately does not hand back arrays for the
    skipped tensors, only their shapes and codecs, so the offsets come from here.
    """
    reader = GGUFReader(str(path))
    return {t.name: (int(t.data_offset), int(t.n_bytes)) for t in reader.tensors}
