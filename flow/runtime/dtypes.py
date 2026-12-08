"""Element sizes and row widths, one table for every spelling.

GGUF writes HF dtype names, safetensors short ones, mlx-kquant's codecs are their own; one map
holds every spelling, and :func:`bytes_per_row` is the one row-width definition -- mlx-kquant's
arithmetic for a codec, an element size for a plain array.
"""

import mlx.core as mx
from mlx_kquant.codec_geometry import CODEC_GEOMETRY, bytes_per_row as kq_bytes_per_row

ELEMENT_BYTES = {"float32": 4, "f32": 4, "float16": 2, "f16": 2, "bfloat16": 2, "bf16": 2,
                 "b16": 2, "f8_e4m3": 1, "f8_e5m2": 1, "bool": 1,
                 "int8": 1, "i8": 1, "u8": 1, "int16": 2, "i16": 2, "u16": 2,
                 "int32": 4, "i32": 4, "u32": 4, "int64": 8, "i64": 8, "u64": 8}

# every spelling of the floating types the stores view their arenas as, to the mlx dtype
MLX_DTYPE = {"float32": mx.float32, "f32": mx.float32,
             "float16": mx.float16, "f16": mx.float16,
             "bfloat16": mx.bfloat16, "bf16": mx.bfloat16, "b16": mx.bfloat16}


def bytes_per_row(codec: str, in_dims: int) -> int:
    """Wire-byte width of one row."""
    return kq_bytes_per_row(codec, in_dims) if codec in CODEC_GEOMETRY \
        else in_dims * ELEMENT_BYTES[codec]