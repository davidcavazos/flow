"""The layout ops: what the loader does to a tensor's bytes on its way into the tree.

The tables live in ``flow/formats/gguf/models/<arch>.py`` as data -- ``{suffix: op}``, where an
op is ``(name, *params)``. This module is the interpreter, and the loader is the only caller, so
the ops run in mlx on the file's own bytes: graph nodes on mmap views, nothing materialized.

``reorder`` is the one with a rule about *where* it runs: on a quantized tensor, a row is a whole
quant block (so the row axis is free) but a column is one element of a block (the packed axis is
not). A reorder on the packed axis of a quantized tensor therefore runs in the leaf, on the
activation -- ``models/<arch>.py`` says which axis, and ``needs_values``/``packed_axis`` tell the
loader which side of that line a tensor is on.
"""

import math

import mlx.core as mx
from mlx_kquant.codec_geometry import CODEC_GEOMETRY, GATHER_ONLY_CODECS
from mlx_kquant.codec_geometry import bytes_per_row as kq_bytes_per_row

# element sizes for the dtypes that are plain arrays
BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1, "int16": 2,
         "int32": 4, "int64": 8}


def bytes_per_row(codec: str, in_dims: int) -> int:
    """Wire-byte width of one row: mlx-kquant's arithmetic for a codec, else an element size."""
    return kq_bytes_per_row(codec, in_dims) if codec in CODEC_GEOMETRY \
        else in_dims * BYTES[codec]


def bytes_per_slot(codec: str, dims: tuple) -> int:
    """Wire bytes of one addressable slice, which is what the store counts slots in: the last dim
    is the row an id addresses, so a slice is the rows above it -- one row for a table, a whole
    expert for a stacked one."""
    return math.prod(dims[1:-1]) * bytes_per_row(codec, dims[-1])


def logical_in(codec: str, wire_last: int) -> int:
    """The logical width a wire array of this codec stands in for: its columns are the codec's
    blocks, ``bytes_per_block`` of them wide, and each block holds ``weights_per_block``."""
    _gs, _bits, bytes_per_block, weights_per_block = CODEC_GEOMETRY[codec]
    return wire_last // bytes_per_block * weights_per_block


def packed_axis(ops) -> bool:
    """An op that permutes along the packed axis: a column there is one element of a quant block,
    not a whole one, so the wire bytes cannot be reordered in place."""
    return any(op[0] == "reorder" and op[1] for op in ops)


def needs_values(ops, codec) -> bool:
    """A quantized tensor that has to leave the wire: only a codec with no matmul (mlx-kquant
    decodes its rows and rejects the matmul ops), whose leaf stays stock."""
    return packed_axis(ops) and codec in GATHER_ONLY_CODECS


def reorder_index(op) -> list:
    """The permutation a reorder applies to the axis it reorders: the first ``front`` elements
    stay where the converter left them, the rest are tiled per head group."""
    _, _axis, hd, front, k, r = op
    tiled = [b * hd + d for b in [j * k + g for g in range(k) for j in range(r)]
             for d in range(hd)]
    return [*range(front), *(front + i for i in tiled)]


def run_ops(value, ops, quantized=False):
    """The ops, run in mlx on the file's own bytes. A reorder on a quantized tensor is the one not
    run here -- the leaf applies it to the activation instead (see ``ReorderedKQuantLinear``)."""
    for op in ops:
        kind = op[0]
        if kind == "reorder" and quantized:
            continue                        # the leaf runs it, on the activation
        if kind == "reshape_last" and value.ndim == 2:
            value = value.reshape(*value.shape, 1)      # mlx's conv layout, a view
        elif kind == "reshape_row" and value.ndim == 1:
            value = value.reshape(1, *value.shape)      # a 1-output Linear, stored flat
        elif kind == "log_negate":
            value = mx.log(-value)                      # the gate, stored as -exp(A_log)
        elif kind == "minus_one":
            value = value - 1                           # a gamma the converter stored as 1 + w
        elif kind == "reorder":
            value = mx.take(value, mx.array(reorder_index(op), dtype=mx.int32), axis=op[1])
        else:
            raise ValueError(f"op {kind!r} is not wired")
    return value
