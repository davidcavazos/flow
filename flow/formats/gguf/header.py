"""The GGUF header: a walk of the kv pairs and the tensor infos, nothing loaded.

mmap + struct in plain Python, once a file. gguf-py's reader reads the same bytes but hands every
element of every metadata array a numpy view -- on a file whose 250k-entry vocabulary lives in the
header that costs seconds; the walk costs the pages the header touches.
"""

import math
import mmap
import struct
from pathlib import Path

from gguf.constants import GGMLQuantizationType
from mlx_kquant.codec_geometry import CODEC_GEOMETRY
from mlx_kquant.codec_geometry import bytes_per_row as kq_bytes_per_row

# ggml type id -> (dtype name, bytes per element) for the types that are plain arrays
NATIVE = {0: ("float32", 4), 1: ("float16", 2), 30: ("bfloat16", 2),
          24: ("int8", 1), 25: ("int16", 2), 26: ("int32", 4), 27: ("int64", 8)}
BYTES = {name: size for name, size in NATIVE.values()}
# the ids gguf-py does not name; mlx-kquant decodes them, so its geometry table is the authority
# 43 is deliberately absent: stq1_0 and mxfp8 share it, and mlx-kquant's loader tells them apart by
# the tensor's span, which a table of ids cannot.
EXTRA = {39: "mxfp4", 40: "nvfp4", 42: "q2_0", 142: "pq2_0", 143: "ptq1_0"}
CODEC = {int(v): k.lower() for k, v in GGMLQuantizationType.__members__.items()} | EXTRA

# kv value type id -> struct format
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
          10: "<Q", 11: "<q", 12: "<d"}
STR, ARR, ALIGN = 8, 9, 32


TOKEN_KEYS = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges")


def read(path, keep: tuple = ()) -> tuple[dict, dict]:
    """``(metadata, tensors)`` for one file. Tensors are ``{name: (shape, dtype, offset, bytes)}``
    with shapes logical (outermost first -- the file writes them innermost-first) and offsets
    absolute in that file. Metadata arrays come back as their length -- what transformers' reader
    hands its builders -- except the keys named in ``keep``, which stay full."""
    with open(path, "rb") as f:
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, 0)
        if magic != b"GGUF" or version not in (2, 3):
            raise ValueError(f"{path}: not a GGUF v2/v3 file")

        off, meta, strings = 24, {}, set()
        for _ in range(n_kv):
            key, off = rd_str(buf, off)
            kind, off = rd_scalar(buf, off)
            if kind == STR:
                value, off = rd_str(buf, off)
            elif kind == ARR:
                item, length = struct.unpack_from("<IQ", buf, off)
                off += 12
                if item == STR:
                    value = []
                    for _ in range(length):
                        s, off = rd_str(buf, off)
                        value.append(s)
                    strings.add(key)
                elif item in SCALAR:
                    value = list(struct.unpack_from(f"<{length}{SCALAR[item][1]}", buf, off))
                    off += length * struct.calcsize(SCALAR[item])
                else:
                    raise ValueError(f"{path}: kv array type {item} for {key}")
            elif kind in SCALAR:
                value, off = rd_scalar(buf, off, SCALAR[kind])
            else:
                raise ValueError(f"{path}: kv type {kind} for {key}")
            meta[key] = value

        infos = []
        for _ in range(n_tensors):
            name, off = rd_str(buf, off)
            nd, off = rd_scalar(buf, off)
            dims = list(struct.unpack_from(f"<{nd}Q", buf, off))
            off += 8 * nd
            codec_id, position = struct.unpack_from("<IQ", buf, off)
            off += 12
            infos.append((name, dims, codec_id, position))

        # the data section starts at the alignment pad after the tensor infos, and every tensor's
        # position in the file is relative to it
        data_off = off + (-off % meta.get("general.alignment", ALIGN))
        tensors = {}
        for name, dims, codec_id, position in infos:
            dtype, element = dtype_of(codec_id)
            shape = tuple(reversed(dims))
            tensors[name] = (shape, dtype, data_off + position, bytes_of(dtype, shape, element))

    return ({k: (len(v) if k in strings and k not in keep else v) for k, v in meta.items()},
            tensors)


def dtype_of(codec_id: int) -> tuple[str, int | None]:
    """``(dtype name, bytes per element)`` -- the element size is None for a packed codec."""
    return NATIVE[codec_id] if codec_id in NATIVE else (CODEC[codec_id], None)


def bytes_per_row(codec: str, in_dims: int) -> int:
    """Wire-byte width of one row: mlx-kquant's arithmetic for a codec, else an element size."""
    return kq_bytes_per_row(codec, in_dims) if codec in CODEC_GEOMETRY \
        else in_dims * BYTES[codec]


def bytes_of(dtype: str, shape: tuple, element: int | None = None) -> int:
    """Wire bytes for a whole tensor: rows x the codec's row width, or elements x element size."""
    if dtype in CODEC_GEOMETRY:
        return math.prod(shape[:-1]) * bytes_per_row(dtype, shape[-1])
    return math.prod(shape) * element


def shards(path) -> list:
    """Every file of a split checkpoint, in order: llama.cpp writes the metadata into the first
    part only, and every part lists its own tensors."""
    path = Path(path).expanduser()
    if "-00001-of-" not in path.name:
        return [path]
    stem = path.name.split("-00001-of-")[0]
    return sorted(p for p in path.parent.glob(f"{stem}-*-of-*.gguf") if p.exists()) or [path]


def rd_scalar(buf, off: int, fmt: str = "<I") -> tuple[int, int]:
    return struct.unpack_from(fmt, buf, off)[0], off + struct.calcsize(fmt)


def rd_str(buf, off: int) -> tuple[str, int]:
    n = struct.unpack_from("<Q", buf, off)[0]
    return bytes(buf[off + 8: off + 8 + n]).decode("utf-8"), off + 8 + n
