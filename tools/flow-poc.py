#!/usr/bin/env python
"""Flow: run GGUF and MLX checkpoints on mlx-vlm, streaming what will not fit.

Everything that already has a library is a library call:

  the header      the stdlib's -- mmap, struct and a walk of the kv pairs and tensor infos, in
                  plain Python, once per file (the libraries' readers pay a per-element numpy
                  view for the 250k-entry vocabulary the GGUF carries in its header)
  the config      ``AutoConfig.from_pretrained(dir, gguf_file=...)`` -- transformers' fast
                  builders where they have the arch, gguf-py's legacy reader for every other
  the name map    ``get_gguf_conversion_mapping`` -- transformers' per-arch mapping, whose
                  renamings and ops are run here, in mlx, on the file's own bytes
  the tokenizer   ``AutoTokenizer.from_pretrained(dir, gguf_file=...)`` in mlx-vlm's
                  ``TokenizerWrapper``
  the model       mlx-vlm's own ``get_model_and_args``, ``ModelConfig``, module tree,
                  ``sanitize`` and ``load_weights`` -- the path its ``load`` takes for a
                  checkpoint directory, so any arch mlx-vlm runs, flow runs
  the codecs      mlx-kquant: ``load_gguf`` (zero-copy mmap views), ``install_kquant_modules``,
                  ``arena_alloc``, and the gather kernels

What is Flow's is one thing: **the store** -- a byte-budgeted LRU of the tensors that will
not fit, read straight off the file. One arena per streamed tensor, page-aligned host memory
wrapped no-copy in a Metal buffer, so the same bytes are a writable memoryview for the reader
and a uint8 wire-byte array for the gather kernels. A hit is a slot number; a miss is one
``preadv`` of that row's byte range straight into the slot it lands in. MoE experts are the
obvious case (GGUF stacks them, so one expert is one contiguous range and no repack is
needed); the n-gram/PLE table runs the same code with a zero-byte arena by default, since its
lookups are a dozen ~90-byte rows a token and those bytes are cheaper to re-read than to keep.

Nothing here imports the ``flow`` package, and nothing on the prefill/decode path uses numpy:
arenas are mlx arrays, ids cross to the host once per call (the LRU has to see them) and come
back as mlx arrays, and flow's own gather is the one thing it compiles.

    tools/flow-poc.py MODEL.gguf                                  # --plan is the default
    tools/flow-poc.py MODEL.gguf "Tell me a short story" --run
    tools/flow-poc.py MODEL.gguf "Tell me a short story" --run --moe-cache-gb 2
    tools/flow-poc.py ~/models/Qwen3.5-0.8B-MLX-4bit "hi" --run
"""

import time

_T0 = time.perf_counter()       # stamped before the imports, so import cost is visible

import argparse
import contextlib
import ctypes
import fcntl
import hashlib
import importlib
import math
import mmap
import os
import resource
import struct
import sys
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import jinja2
import mlx.core as mx
import mlx.nn as nn
from gguf.constants import GGMLQuantizationType, MODEL_ARCH, MODEL_ARCH_NAMES
from gguf.tensor_mapping import get_tensor_name_map
from mlx.utils import tree_flatten, tree_map_with_path
from transformers import AutoConfig, AutoTokenizer
from transformers.integrations.gguf.gguf_config_mapping import GGUF_CONFIG_ARCHS
from transformers.integrations.gguf.gguf_tokenizer_mapping import (
    GGUF_TOKENIZER_MAPPING, convert_gguf_tokenizer)
import mlx_kquant as kq
from mlx_kquant.codec_geometry import CODEC_GEOMETRY, GATHER_ONLY_CODECS as GATHER_ONLY
from mlx_kquant.codec_geometry import bytes_per_row as kq_bytes_per_row
from mlx_kquant.nn import (
    KQuantEmbedding, KQuantLinear, KQuantSwitchLinear, install_kquant_modules)
from mlx_vlm.tokenizer_utils import TokenizerWrapper
from mlx_vlm.utils import get_model_and_args, update_module_configs

# The header walk is the stdlib's (mmap + struct, below): transformers' GGUF reader imports torch
# at module scope and this tool runs on mlx alone, and gguf-py's torch-free reader costs a numpy
# view per element of every metadata array -- 3.3 s on a file that ships its vocabulary. The name
# map and the codec ids stay gguf-py's, and every other torch-free building block transformers
# has (its config builders, its tokenizer builder) is called directly.
NATIVE = {0: ("float32", 4), 1: ("float16", 2), 30: ("bfloat16", 2),
          24: ("int8", 1), 25: ("int16", 2), 26: ("int32", 4), 27: ("int64", 8)}
BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1, "int16": 2, "int32": 4, "int64": 8}
# gguf-py names 34 of the codecs on the wire; mlx-kquant decodes a few newer ones, and it is the
# authority on those (it is the code that decodes them) -- q2_0 (ggml type 42) among them.
# Type 43 is deliberately absent: stq1_0 and mxfp8 share it and mlx-kquant's loader tells them
# apart by the tensor's span, which a table of ids cannot.
EXTRA_IDS = {39: "mxfp4", 40: "nvfp4", 42: "q2_0", 142: "pq2_0", 143: "ptq1_0"}
GGML_NAME = {int(v): k.lower() for k, v in GGMLQuantizationType.__members__.items()}
GGML_NAME |= EXTRA_IDS

F_RDAHEAD, F_NOCACHE = 45, 48  # macOS's real cache knobs, from <sys/fcntl.h>: fcntl commands
_libc = ctypes.CDLL(None)       # mlock/munlock live here; --pin pins the arenas with it
# --verify N: cross-check N streamed rows per leaf against the file (a fresh pread of the same
# range), and digest the rows each lookup touched so two cache sizes can be diffed line for line.
# The resident reference for the n-gram table is past the Metal cap on this machine, so the check
# runs where the work happens: the arena's bytes against the file's, the shard-ownership
# assumption the leaf is built on, and one digest line per leaf.
VERIFY = 0
GRAY, RESET = "\033[90m", "\033[0m"


# ------------------------------------------------------------------ where the wall clock went
def n_rows(indices) -> int:
    """How many rows a leaf call routes -- the meter must not cost a GPU copy to read it
    (`mx.array(x)` copies), so ask the array for its size and only fall back to a copy."""
    return int(indices.size) if hasattr(indices, "size") else len(indices)


def human_bytes(n) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if unit == "B" and n < 1000:
            return f"{int(n)} B"
        if n < 1000:
            return f"{n:.2f} {unit}" if n < 10 else f"{n:.1f} {unit}"
        n /= 1000.0
    return f"{n:.1f} PB"


def human_seconds(s) -> str:
    if s < 1:
        return f"{s:.2f}s"
    if s < 60:
        return f"{s:.1f}s"
    m, s = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def phys_footprint():
    """macOS's own number for a process -- what Activity Monitor calls Physical Footprint, the one
    the memory-pressure ledger uses (peak RSS via resource, wired size via mlx). rusage_info_v0
    straight from <sys/resource.h>: uuid, six counters, wired, resident, footprint."""
    buf = ctypes.create_string_buffer(256)
    if ctypes.CDLL("libSystem.B.dylib").proc_pid_rusage(os.getpid(), 0, buf) != 0:
        return None
    return struct.unpack_from("<Q", buf, 72)[0]


def memline(limit_note: str = "") -> str:
    """The memory ledger in one line: mlx's active and cached device memory, its peak, the
    process's physical footprint and peak RSS, and the limit the run is under."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss      # bytes on macOS
    foot = phys_footprint()
    return (f"memory:  active {human_bytes(mx.get_active_memory())} | "
            f"cache {human_bytes(mx.get_cache_memory())} | "
            f"peak {human_bytes(mx.get_peak_memory())} MLX | "
            f"footprint {human_bytes(foot) if foot is not None else '?'} | "
            f"peak RSS {human_bytes(rss)}{limit_note}")


def tick(label: str) -> None:
    """Time since the previous tick, on stderr -- one line per phase, so the slow one is named."""
    global _T0
    now = time.perf_counter()
    print(f"time  {label}: {now - _T0:.2f}s", file=sys.stderr)
    _T0 = now


# ------------------------------------------------------------------ the two registry patches
# Transformers owns the GGUF->HF mapping for the architectures it knows. Adding one is a
# registry entry, not a fork -- this is the whole qwen4exp patch, and the only one the test
# corpus needs (llama.cpp's gguf-py has the authoritative multi-arch TensorNameMap including
# qwen4exp; the installed 0.19 has neither it nor a size for q2_0).
def qwen4exp_config(metadata: dict, tensor_names: tuple, prefix: str = "qwen4exp") -> dict:
    key = lambda name: metadata[f"{prefix}.{name}"]  # noqa: E731
    head_dim = key("attention.key_length")
    return {
        "model_type": "qwen4_exp_text",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "vocab_size": metadata["tokenizer.ggml.tokens"],       # a length: the reader keeps counts
        "hidden_size": key("embedding_length"),
        "num_hidden_layers": key("block_count"),
        "num_attention_heads": key("attention.head_count"),
        "num_key_value_heads": key("attention.head_count_kv"),
        "head_dim": head_dim,
        "rms_norm_eps": key("attention.layer_norm_rms_epsilon"),
        "max_position_embeddings": key("context_length"),
        "full_attention_interval": key("full_attention_interval"),
        "linear_conv_kernel_dim": key("ssm.conv_kernel"),
        "linear_key_head_dim": key("ssm.state_size"),
        "linear_num_key_heads": key("ssm.group_count"),
        "linear_num_value_heads": key("ssm.inner_size") // key("ssm.state_size"),
        "linear_value_head_dim": key("ssm.state_size"),
        "num_experts": key("expert_count"),
        "num_experts_per_tok": key("expert_used_count"),
        "moe_intermediate_size": key("expert_feed_forward_length"),
        "shared_expert_intermediate_size": key("expert_shared_feed_forward_length"),
        # an all-MoE checkpoint has no dense FFN for llama.cpp to describe, so the key is
        # absent and the mapping omits it; mlx-vlm requires it, and the shared expert is the
        # only size it could be
        "intermediate_size": key("expert_shared_feed_forward_length"),
        "rope_parameters": {
            "rope_theta": key("rope.freq_base"),
            "mrope_section": [s for s in key("rope.dimension_sections") if s],
            "partial_rotary_factor": key("rope.dimension_count") / head_dim,
        },
        "tie_word_embeddings": "output.weight" not in tensor_names,
        # the model's eos, not the tokenizer's: llama.cpp's converter writes ple.eos_token_id
        # straight from the HF config's eos, and this architecture needs it -- the n-gram layer
        # hashes it (it is the context fill value). Generation still stops on the tokenizer's.
        "eos_token_id": metadata.get(f"{prefix}.ple.eos_token_id")
        or metadata.get("tokenizer.ggml.eos_token_id"),
        # two keys the GGUF cannot state, taken from the reference config.json (and mlx-vlm's own
        # defaults, which agree): the gate activation on the gated-delta norm -- whose class raises
        # on transformers' None -- and the n-gram table's shard count, 128 shards of 2,500,012
        # rows. The shard count only moves leaf granularity, not values: the file writes the table
        # as one tensor either way.
        "output_gate_type": "sigmoid",
        "split_ngram_parts": 128,
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
        # mlx-vlm's own fields, spelled its way
        "hc_count": key("hyper_connection.count"),
        "hc_lowrank": key("hyper_connection.low_rank"),
        "indexer_n_heads": key("attention.indexer.head_count"),
        "indexer_kv_heads": 1,
        "indexer_head_dim": key("attention.indexer.key_length"),
        "indexer_budget": key("attention.indexer.top_k"),
        "indexer_compress_ratio": next((c for c in key("attention.compress_ratios") if c), 4),
        # llama.cpp numbers the PLE layers from zero, mlx-vlm from one
        "ple_layer_ids": [int(x) + 1 for x in key("ple.layers")],
        "ple_embed_dim": key("embedding_length_per_layer_input") * key("ple.heads_per_ngram")
        * (key("ple.ngram_size") - 1),
        "ple_conv_kernel_size": key("ple.conv_kernel"),
        "ngram_size": key("ple.ngram_size"),
        "heads_per_ngram": key("ple.heads_per_ngram"),
        "ngram_vocab_size_base": min(key("ple.head_vocab_sizes")) - 1,
        "layer_types": ["linear_attention" if r else "full_attention"
                        for r in key("attention.recurrent_layers")],
    }


# qwen4exp's own rows of the name table, in the table's section below: PLE (the n-gram lookup),
# hyper-connections (which replace every layer norm on this arch), and the QSA indexer. The
# transformers path that would supply this map (GGUF_ARCHS["qwen4exp"]) needs torch, and the pinned
# gguf-py has no entry for the architecture, so the table is flow's.
QWEN4EXP = {
    ".ple_key.weight": ".ple.key_proj.weight",
    ".ple_value.weight": ".ple.value_proj.weight",
    ".ple_norm_key.weight": ".ple.norm_key.weight",
    ".ple_norm_query.weight": ".ple.norm_query.weight",
    ".ple_norm_conv.weight": ".ple.norm_conv.weight",
    ".ple_conv1d.weight": ".ple.conv1d.weight",
    ".hc_attn_down.weight": ".attn_hyper_connection.input_mix_weight_down.weight",
    ".hc_attn_up.weight": ".attn_hyper_connection.input_mix_weight_up.weight",
    ".hc_attn_inject.weight": ".attn_hyper_connection.block_inject_weight.weight",
    ".hc_attn_norm.weight": ".attn_hyper_connection.hc_norm.weight",
    ".hc_ffn_down.weight": ".mlp_hyper_connection.input_mix_weight_down.weight",
    ".hc_ffn_up.weight": ".mlp_hyper_connection.input_mix_weight_up.weight",
    ".hc_ffn_inject.weight": ".mlp_hyper_connection.block_inject_weight.weight",
    ".hc_ffn_norm.weight": ".mlp_hyper_connection.hc_norm.weight",
    ".indexer.q_norm.weight": ".self_attn.indexer.q_layernorm.weight",
    ".indexer.k_norm.weight": ".self_attn.indexer.k_layernorm.weight",
    # the checkpoint splits the indexer's one fused Linear; the rows are [q | k] in that order
    ".indexer.q_proj.weight": ".self_attn.indexer.index_qk_proj.weight",
    ".indexer.k_proj.weight": ".self_attn.indexer.index_qk_proj.weight",
}


# The arch-gated patches. A builder for an architecture transformers' registry cannot name at
# all, and a fix for one whose config the registry builds wrong -- both keyed by arch, so an
# architecture that needs neither runs on the libraries untouched, and a patch cannot move a
# key that is a scalar somewhere else.
CONFIG_PATCH = {"qwen4exp": qwen4exp_config}
# (an architecture whose name map the libraries cannot serve gets rows in NAME_TABLE, not a patch)

# Keys a GGUF physically cannot state, at the values HF's own dataclass defaults use -- a file
# carries a rope theta, never a rope *type*. Transformers' builders can only set what the file
# says, so they omit these; mlx-vlm's dataclasses require them, and its own __post_init__ turns
# HF's spelling (rope_type) into its own (type). Filled, never overwriting: the file wins whenever
# it says anything. This is the only generic patch; everything else is keyed by architecture.
HF_DEFAULTS = {"rope_parameters": {"rope_type": "default"}}


def fill_hf_defaults(config: dict) -> dict:
    for key, defaults in HF_DEFAULTS.items():
        if not isinstance(config.get(key), dict):
            continue
        for name, value in defaults.items():
            config[key].setdefault(name, value)
    return config


def gemma4_config_fix(config: dict) -> dict:
    """gemma4: the file states the kv heads as one number per layer (it is a hybrid); the config
    class wants one int. transformers' own lfm2 builder takes the max for the same reason."""
    for key in ("num_key_value_heads", "num_attention_heads"):
        if isinstance(config.get(key), list):
            config[key] = max(config[key])
    return config


CONFIG_FIX = {"gemma4": gemma4_config_fix, "gemma4_text": gemma4_config_fix}

# mlx-vlm chooses its module by the config's model_type, and the GGUF config builders name the
# text config (qwen3_5_text) where the canonical checkpoint names the wrapper (qwen3_5, with a
# nested text_config). The wrapper is the canonical one, so that is the one to build -- keyed by
# arch, and only where the two spellings exist at all.
MODULE = {"qwen35": "qwen3_5", "qwen35moe": "qwen3_5_moe", "qwen4exp": "qwen4_exp"}


# ---------------------------------------------------------------------------- gguf, via libraries
def shards(path: Path) -> list:
    """Every file of a split checkpoint, in order: llama.cpp writes the metadata into the
    first part only, and every part lists its own tensors."""
    path = Path(path).expanduser()
    if "-00001-of-" not in path.name:
        return [path]
    stem = path.name.split("-00001-of-")[0]
    found = sorted(p for p in path.parent.glob(f"{stem}-*-of-*.gguf") if p.exists())
    return found or [path]


# The header walk, in the stdlib: two counts, ``kv_count`` (key, type, value) pairs,
# ``tensor_count`` (name, ndims, dims, type, position) records, an alignment pad, the data. All
# little-endian, all plain Python. gguf-py's reader is the library and reads the same bytes, but
# it hands every element of every KV array a numpy view -- on a file whose 250k-entry vocabulary
# lives in the header that costs 3.3 s a read (this file, measured), and the tool reads the header
# three times. mmap keeps the walk to the pages the header actually touches: 0.1 s, once.
SCALAR = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
          6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
STR, ARR, ALIGN = 8, 9, 32
WALKED: dict[str, tuple] = {}


def rd_str(buf, off: int) -> tuple[str, int]:
    n = struct.unpack_from("<Q", buf, off)[0]
    return bytes(buf[off + 8: off + 8 + n]).decode("utf-8"), 8 + n


def header(path) -> tuple[dict, list, int, set]:
    """``(metadata, [(name, dims, codec id, offset)], data_offset, string arrays)``, once a file.
    Values are plain Python; the string-array keys are named separately because that is the one
    thing transformers' reader convention changes about them."""
    path = str(Path(path).expanduser())
    if path in WALKED:
        return WALKED[path]
    f = open(path, "rb")
    buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, 0)
    assert magic == b"GGUF" and version in (2, 3), f"{path}: not a GGUF v2/v3 file"
    off, meta, str_arrays = 24, {}, set()
    for _ in range(n_kv):
        key, n = rd_str(buf, off)
        off += n
        kind = struct.unpack_from("<I", buf, off)[0]
        off += 4
        if kind == STR:
            meta[key], n = rd_str(buf, off)
            off += n
        elif kind in SCALAR:
            fmt, size = SCALAR[kind]
            meta[key] = struct.unpack_from("<" + fmt, buf, off)[0]
            off += size
        elif kind == ARR:
            it, alen = (struct.unpack_from("<IQ", buf, off))
            off += 12
            if it == STR:
                out = []
                for _ in range(alen):
                    s, n = rd_str(buf, off)
                    off += n
                    out.append(s)
                str_arrays.add(key)
            else:
                fmt, size = SCALAR[it]
                out = list(struct.unpack_from(f"<{alen}{fmt}", buf, off)) if alen else []
                off += alen * size
            meta[key] = out
        else:
            raise ValueError(f"kv type {kind} for {key}")
    tensors = []
    for _ in range(n_tensors):
        name, n = rd_str(buf, off)
        off += n
        nd = struct.unpack_from("<I", buf, off)[0]
        off += 4
        dims = list(struct.unpack_from(f"<{nd}Q", buf, off))
        off += 8 * nd
        codec, pos = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensors.append((name, dims, codec, pos))
    out = (meta, tensors, off + (-off % meta.get("general.alignment", ALIGN)), str_arrays)
    WALKED[path] = out
    return out


def read_metadata(path, keep=()) -> tuple[dict, tuple]:
    """``(metadata, tensor names)``, spelled the way transformers' own reader spells it so its
    torch-free builders can be handed the result: numeric arrays as lists, string arrays as their
    length unless named in ``keep`` (the vocabulary and the merge table are what its tokenizer
    builder asks for), everything else as its value."""
    meta, tensors, _, str_arrays = header(path)
    return ({k: (len(v) if k in str_arrays and k not in keep else v)
             for k, v in meta.items()}, tuple(n for n, _, _, _ in tensors))


def headers(paths) -> dict:
    """``{name: (shard, absolute_offset, nbytes, logical_dims, codec)}`` across every part --
    the header walk only, so a 40 GB part costs its header. Shapes come back logical
    (outermost first); the file writes them innermost-first."""
    table = {}
    for i, path in enumerate(paths):
        _meta, tensors, data_offset, _sa = header(path)
        for name, dims, codec_id, pos in tensors:
            codec = NATIVE.get(codec_id, (None,))[0] or GGML_NAME[codec_id]
            shape = tuple(reversed(dims))            # the file writes them innermost-first
            # the wire size of the whole tensor: rows x the bytes one row costs, mlx-kquant's
            # own arithmetic for a codec (an element's size for a native one)
            table[name] = (i, data_offset + pos,
                           math.prod(shape[:-1]) * bytes_per_row(codec, shape[-1]),
                           shape, codec)
    return table


def bytes_per_row(codec: str, in_dims: int) -> int:
    """Wire-byte width of one row -- mlx-kquant's own arithmetic for a codec, else an element."""
    return kq_bytes_per_row(codec, in_dims) if codec in CODEC_GEOMETRY else in_dims * BYTES[codec]


def logical_in(codec: str, wire_last: int) -> int:
    """The logical width a wire array of this codec stands in for: its columns are the codec's
    blocks, ``bytes_per_block`` of them wide, and each block holds ``weights_per_block``."""
    _gs, _bits, bytes_per_block, weights_per_block = CODEC_GEOMETRY[codec]
    return wire_last // bytes_per_block * weights_per_block


def allocate_slots(capacity: dict, budgets: dict, min_slots: int = 16) -> dict:
    """Slots per streamed tensor, the budget split evenly across the tensors that share it and
    capped at each tensor's own table -- a tensor cannot hold more slices than it has -- with the
    bytes a cap frees going back to the tensors that can still use them, so a budget past the
    corpus allocates the corpus. ``capacity`` is ``{name: (slices, bytes per slice)}``, and a
    tensor with no budget gets no arena at all: every lookup reads the file."""
    out, groups = {}, {}
    for name, budget in budgets.items():
        groups.setdefault(budget, []).append(name)
    for budget, group in sorted(groups.items()):
        live, left = list(group), float(budget)
        while live:
            share = left / len(live)
            capped = [n for n in live if share >= capacity[n][0] * capacity[n][1]]
            if not capped:
                # every tensor that shares a budget gets a share, down to the floor -- and a
                # streamed tensor with no budget gets the floor, since a call has to land its
                # routings somewhere
                for n in live:
                    out[n] = max(min_slots, int(share // capacity[n][1]))
                break
            for n in capped:
                left -= capacity[n][0] * capacity[n][1]
                out[n] = capacity[n][0]
                live.remove(n)
    return out


def bytes_per_slot(codec: str, dims: tuple):
    """Wire bytes of one addressable slice, which is what the store counts slots in: the last dim
    is the row an id addresses, so a slice is the rows above it -- one row for a table, a whole
    expert for a stacked one."""
    return math.prod(dims[1:-1]) * bytes_per_row(codec, dims[-1])


# ------------------------------------------------------------------ the name table
# gguf-py's TensorNameMap -- llama.cpp's own map, and torch-free -- is the general case. It
# spells names the way *transformers'* tree spells them, and mlx-vlm's tree was written apart
# from that on the gated-delta block, the router and the stacked experts (measured on the 0.8B:
# none of gguf-py's qwen35 names land on an mlx-vlm parameter). So the library's map runs where
# it agrees with the tree mlx-vlm built, and this table is the delta -- keyed by arch, so an
# architecture the libraries agree on needs nothing. Every landing is checked against the tree.
NAME_TABLE = {"qwen35": {
    ".attn_q.weight": ".self_attn.q_proj.weight",
    ".attn_k.weight": ".self_attn.k_proj.weight",
    ".attn_v.weight": ".self_attn.v_proj.weight",
    ".attn_output.weight": ".self_attn.o_proj.weight",
    ".attn_q_norm.weight": ".self_attn.q_norm.weight",
    ".attn_k_norm.weight": ".self_attn.k_norm.weight",
    ".attn_qkv.weight": ".linear_attn.in_proj_qkv.weight",
    ".attn_gate.weight": ".linear_attn.in_proj_z.weight",
    ".ssm_conv1d.weight": ".linear_attn.conv1d.weight",
    ".ssm_norm.weight": ".linear_attn.norm.weight",
    ".ssm_out.weight": ".linear_attn.out_proj.weight",
    ".ssm_alpha.weight": ".linear_attn.in_proj_a.weight",
    ".ssm_beta.weight": ".linear_attn.in_proj_b.weight",
    ".ssm_a": ".linear_attn.A_log",
    ".ssm_dt.bias": ".linear_attn.dt_bias",
    ".attn_norm.weight": ".input_layernorm.weight",
    ".post_attention_norm.weight": ".post_attention_layernorm.weight",
    ".ffn_gate.weight": ".mlp.gate_proj.weight",
    ".ffn_up.weight": ".mlp.up_proj.weight",
    ".ffn_down.weight": ".mlp.down_proj.weight",
    # the MoE block: the router gate, the stacked routed experts, the shared expert
    ".ffn_gate_inp.weight": ".mlp.gate.weight",
    ".ffn_gate_inp_shexp.weight": ".mlp.shared_expert_gate.weight",
    ".ffn_gate_exps.weight": ".mlp.switch_mlp.gate_proj.weight",
    ".ffn_up_exps.weight": ".mlp.switch_mlp.up_proj.weight",
    ".ffn_down_exps.weight": ".mlp.switch_mlp.down_proj.weight",
    ".ffn_gate_shexp.weight": ".mlp.shared_expert.gate_proj.weight",
    ".ffn_up_shexp.weight": ".mlp.shared_expert.up_proj.weight",
    ".ffn_down_shexp.weight": ".mlp.shared_expert.down_proj.weight",
}}
NAME_TABLE["qwen35moe"] = NAME_TABLE["qwen35"]
# qwen4exp is the qwen35 name shape -- the gated-delta block, the router, the stacked experts --
# plus what only it has: PLE, hyper-connections in place of every layer norm, and the QSA indexer
# (whose one fused Linear the checkpoint writes as two, q rows then k rows).
NAME_TABLE["qwen4exp"] = NAME_TABLE["qwen35"] | QWEN4EXP
# The wrapper archs (mlx-vlm's qwen3_5 / qwen3_5_moe / qwen4_exp, the canonical spelling) put the
# text model under language_model., and their sanitize_key only renames the *checkpoint* spellings
# (model.language_model.*, model.visual*, lm_head*) -- not a plain model.* path. So the names
# arrive at the tree already prefixed, the way the reference's loader prefixes them.
PREFIX = {"qwen35": "language_model.", "qwen35moe": "language_model.",
          "qwen4exp": "language_model."}

ROOT_TABLE = {"token_embd.weight": "model.embed_tokens.weight",
              "output_norm.weight": "model.norm.weight",
              "output.weight": "lm_head.weight",
              # the final hyper-connection mixer, which on this arch is the last op before the
              # head -- there is no model.norm -- and the n-gram table, which the tree keeps
              # sharded so main re-keys it per shard rather than landing it here
              "output_hc_down.weight": "model.hyper_connection_mixer.input_mix_weight_down.weight",
              "output_hc_up.weight": "model.hyper_connection_mixer.input_mix_weight_up.weight",
              "output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight"}

# The few layout ops that are neither the mapping's to give (torch) nor the model's own sanitize
# to do (norms, the conv moveaxis): the conv layout as a view, the gate stored as -exp(A_log),
# and the router of a 1-output Linear, stored flat. All three only apply to a tensor that is not
# quantized -- a quantized one stays on the wire and its leaf does the arithmetic.
OPS = {".ssm_conv1d.weight": "reshape_last", ".ple_conv1d.weight": "reshape_last",
       ".ssm_a": "log_negate", ".ffn_gate_inp_shexp.weight": "reshape_row"}
# The zero-centred gammas. llama.cpp's converter writes every norm as 1 + w (conversion/qwen.py:
# "norm.weight" -> data + 1, plus the *_norm/q_layernorm names the generic rule misses), because
# transformers' classes for this arch are zero-centred -- and mlx-vlm's Qwen4ExpRMSNorm is too, so
# the file's number has to come back down by one. The gated norm on the gated-delta block is the
# exception the converter names (plain w, initialised to ones), so it gets nothing.
OPS_ARCH = {"qwen4exp": {"output_hc_norm.weight": "minus_one",
                         ".hc_attn_norm.weight": "minus_one",
                         ".hc_ffn_norm.weight": "minus_one",
                         ".attn_q_norm.weight": "minus_one",
                         ".attn_k_norm.weight": "minus_one",
                         ".indexer.q_norm.weight": "minus_one",
                         ".indexer.k_norm.weight": "minus_one",
                         ".ple_norm_key.weight": "minus_one",
                         ".ple_norm_query.weight": "minus_one",
                         ".ple_norm_conv.weight": "minus_one"}}


def op_for(arch: str, suffix: str):
    """The op a name needs: the architecture's own table first, the shared one otherwise."""
    return OPS_ARCH.get(arch, {}).get(suffix) or OPS.get(suffix)

# One module tree landing that the file writes as two tensors, in the order the module wants the
# rows. The order is the converter's, not the file's -- it lists its tensors in its own order.
FUSED = {"self_attn.indexer.index_qk_proj.weight":
         (".indexer.q_proj.weight", ".indexer.k_proj.weight")}

# The v-side reorder: the converter stores the gated-delta projections with the v-side rows
# tiled per head group and the tree wants them grouped, the [q | k] prefix rows left where they
# are. It is a permutation, so it changes nothing -- but *where* it runs depends on the axis: on a
# quantized tensor a row is a whole quant block (the row axis is free) while a column is one
# element of a block (the packed axis is not). It only exists when r > 1, and on a quantized
# tensor it runs in the leaf, on the activation -- see ``ReorderedKQuantLinear``.
REORDER = {".attn_gate.weight": (0, 128, 0), ".ssm_alpha.weight": (0, 1, 0),
           ".ssm_beta.weight": (0, 1, 0), ".ssm_a": (0, 1, 0),
           ".ssm_dt.bias": (0, 1, 0), ".ssm_out.weight": (1, 128, 0),
           ".attn_qkv.weight": (0, 128, "2kd"), ".ssm_conv1d.weight": (0, 128, "2kd")}
REORDER_ARCHS = {"qwen35", "qwen35moe", "qwen4exp"}
# qwen4exp is in it: the converter's qwen4exp class inherits the same
# _LinearAttentionVReorderBase as qwen35, so its v-side rows are tiled the same way (16 key heads
# x 3), so out_proj's reorder fires on quantized bytes -- the one the wire cannot reorder.


def name_map(paths, config, arch: str) -> dict:
    """``{gguf_name: (hf_path, [ops])}`` -- the table where mlx-vlm and gguf-py spell the name
    apart, gguf-py's map everywhere else, plus the reorder the converter needs undoing. The last
    hop is the model's own sanitize, run once over the whole dict in main."""
    meta, _ = read_metadata(paths[0])
    # every part of a split checkpoint: llama.cpp writes the metadata into part 1 and distributes
    # the tensors over all of them, so the first part's names are not the model's names
    names = list(headers(paths))
    table = NAME_TABLE.get(arch)
    tmap = get_tensor_name_map(getattr(MODEL_ARCH, arch.upper()),
                               meta[f"{arch}.block_count"]) if table is None else None
    aliased = {canon: key for key, (t, canon) in tmap.mapping.items() if key != canon} \
        if tmap else {}
    k = config.get("linear_num_key_heads")
    r = (config.get("linear_num_value_heads") or 0) // k if k else 1   # the tiling factor
    out = {}
    for name in names:
        suffix = "." + name.split(".", 2)[2] if name.startswith("blk.") else name
        base = name[: -len(".weight")] if name.endswith(".weight") else name
        if table and suffix in table:
            path = f"model.layers.{name.split('.')[1]}{table[suffix]}"
        elif name in ROOT_TABLE:
            path = ROOT_TABLE[name]
        elif aliased.get(base):
            path = aliased[base]
        else:
            path = name
        if arch in PREFIX:
            path = PREFIX[arch] + path
        op = op_for(arch, suffix)
        ops = [(op,)] if op else []
        if arch in REORDER_ARCHS and r > 1 and suffix in REORDER:
            axis, hd, front = REORDER[suffix]
            front = 2 * config["linear_key_head_dim"] * k if front == "2kd" else front
            ops.append(("reorder", axis, hd, front, k, r))
        out[name] = (path, ops)
    return out


def packed_axis(ops) -> bool:
    """An op that permutes along the packed axis: a column there is one element of a quant block,
    not a whole one, so the wire bytes cannot be reordered in place."""
    return any(op[0] == "reorder" and op[1] for op in ops)


def needs_values(ops, codec) -> bool:
    """A quantized tensor that has to leave the wire to take its reorder: only a codec with no
    matmul (mlx-kquant decodes its rows and rejects the matmul ops), whose leaf stays stock. Every
    other quantized landing keeps its bytes and has the permutation applied in the leaf."""
    return packed_axis(ops) and codec in GATHER_ONLY


def reorder_index(op) -> list:
    """The permutation a reorder applies to the axis it reorders: the first ``front`` elements
    stay where the converter left them, the rest are tiled per head group."""
    _, _axis, hd, front, k, r = op
    tiled = [b * hd + d for b in [j * k + g for g in range(k) for j in range(r)]
             for d in range(hd)]
    return [*range(front), *(front + i for i in tiled)]


def run_ops(value, ops, config, quantized=False):
    """The layout ops, run in mlx on the file's own bytes -- graph nodes on mmap views, nothing
    materialized. A reorder on a quantized tensor is the one not run here: on the packed axis a
    column is part of a block, and on the row axis a gather is still a copy, so the leaf applies
    it to the activation instead -- see ``ReorderedKQuantLinear``."""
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
            value = value - 1       # a zero-centred gamma, which the converter stored as 1 + w
        elif kind == "reorder":
            value = mx.take(value, mx.array(reorder_index(op), dtype=mx.int32), axis=op[1])
        else:
            raise ValueError(f"op {kind} is not wired")
    return value


# ------------------------------------------------------------------------------- the store
class Store:
    """A byte-budgeted LRU of the tensors that will not fit, read straight off the file.

    One arena per streamed tensor: ``kq.arena_alloc`` hands back page-aligned host memory
    wrapped no-copy in a Metal buffer, so the resident set *is* the arena and the engine's
    expert ids come back remapped to slots. A hit is a slot number; a miss is one ``preadv``
    of that row's byte range into the slot it lands in. The budget is split evenly across the
    tensors and capped at each tensor's own table -- a tensor cannot hold more rows than it
    has -- and the bytes the caps free go back to the tensors that can still use them, so a
    budget past the corpus allocates the corpus.

    A tensor whose slice is a single row -- the n-gram table -- is the one that can run with no
    cache at all: its lookups are a dozen ~90-byte rows a token, its arena stages a call, every
    lookup is a read, and the LRU has nothing to hold. A stacked expert cannot: a call routes to
    top_k of them, so it needs slots to land in even on a zero budget -- it gets the floor, and a
    call bigger than the arena runs in fits. Give the table a budget and it is an ordinary LRU
    again, same code, for a machine that can afford it.

    Ids cross to the host once per call (the LRU has to see them) and go back as mlx arrays.
    mlx-vlm hands the same indices array to all three projections of a layer, so the first
    caller's drain answers for the layer (`host_ids`) -- 41 pipeline breaks a token, not 123.
    That is the cheap half of the tax; the rest is why the leaf skips the host entirely when
    the arena is the whole table. Pin the arenas and put them in mlx-kquant's residency set by
    default -- an arena the kernel can reclaim is not a cache, and an arena the GPU has to map
    per access costs the gather 3-4x past the box's headroom.
    """

    def __init__(self, paths, tensors, top_k, moe_budget=0.0, ple_budget=0.0,
                 threads=8, nocache=False, layer_resolve=True, min_slots=16, stream_rows=8192,
                 pin=True, residency=True, ids_memo=True):
        self.tensors = tensors          # name -> (codec, logical_dims, bytes per slice)
        self.paths = [Path(p).expanduser() for p in paths]
        self.fds = {i: os.open(str(p), os.O_RDONLY) for i, p in enumerate(self.paths)}
        self.ranges = headers(self.paths)
        self.moe_budget, self.ple_budget = moe_budget, ple_budget
        # only a single-row tensor stages a call; a stacked expert gets the floor of slots, since
        # a call routes top_k experts into it (sizing that arena by stream_rows costs a GB per
        # tensor per layer, which is how a 6 GB run asked Metal for 775 GB)
        self.stream = {n: int(stream_rows) for n, b in self.budgets().items()
                       if not b and math.prod(self.tensors[n][1][1:-1]) == 1}
        self.nocache, self.threads, self.layer_resolve = nocache, max(1, int(threads)), layer_resolve
        # mlx-kquant's feeder design is "arena_alloc + mlock", and BigMoeOnEdge pins its cache the
        # same way: the arena is the only copy the gather sees, so its pages must stay put.
        self.pin, self.pinned, self.pin_failed = bool(pin), 0, 0
        # ...and the other half of the same design: mlx-kquant's own residency set keeps the
        # arena's GPU mappings resident without spending MLX's wired budget. Unpinned, an arena
        # over ~1 GB costs the gather 10x (measured: 2.6 ms/call at 4 GB vs 0.27 ms wired).
        self.residency, self.wired, self.wire_failed = bool(residency), 0, 0
        # one drain per layer, not per leaf: mlx-vlm hands the SAME indices array to all three
        # projections, so the first caller's tolist() answers for the layer. Keyed by object
        # identity and holding the array, so a hit is the same values by construction.
        self.ids_memo, self.memo, self.memo_miss = bool(ids_memo), 0, 0
        self.idmemo = None
        if nocache:
            for fd in self.fds.values():        # the arena is the cache, not the page cache
                fcntl.fcntl(fd, F_NOCACHE, 1)
                fcntl.fcntl(fd, F_RDAHEAD, 0)
        self.pool = ThreadPoolExecutor(max_workers=self.threads) if self.threads > 1 else None
        self.min_slots = max(int(min_slots), 2 * top_k)
        # a layer's projections route the same experts (measured: identical id lists ~93% of the
        # time), so one resolve fills all three arenas and reads every miss in one batch
        self.group = {n: [n] + [m for m in tensors if m.split(".")[1] == n.split(".")[1]
                                and m != n] for n in tensors}
        self.slots = self.allocate()
        self.arenas, self.hot, self.free = {}, {}, {}
        self.hit = self.miss = self.bytes_read = 0
        self.read_s = self.resolves = 0
        # phase buckets (host wall clock, per bucket) -- where the token actually goes
        self.t = {k: 0.0 for k in ("sync", "lru", "readwall", "enqueue", "leaf")}
        self.ncalls = self.nfits = self.nfast = 0
        # the per-token ledger: the same buckets split by phase, and the counts that go with them
        # (BigMoeOnEdge reports MiB/token and s/token split into compute, disk and cache -- this
        # is flow's version, plus the two things only this implementation can see: how many times
        # a token breaks the GPU's command stream, and how much of the run is the LRU's own book).
        self.phase = "load"
        self.phases = ("load", "prefill", "decode")
        self.p = {ph: defaultdict(float) for ph in self.phases}
        self.pt = {ph: defaultdict(float) for ph in self.phases}
        self._stack = []                     # the bucket stack (disjoint buckets, see bucket())
        self.reads = 0                       # successful preadv calls
        self.evict = 0                       # victims taken by a miss
        self.gathers = self.rows = 0         # GPU work actually enqueued, and its rows
        self.faults = {}                     # sampled at the phase boundary, from main()
        self.seen, self.verified = {}, {}      # --verify: rows checked and digested, per leaf
        for name, (codec, dims, per) in tensors.items():
            n = self.slots[name]
            shape = [max(n, self.stream.get(name, 0))] + list(dims[1:-1]) + [
                bytes_per_row(codec, dims[-1])]
            assert math.prod(shape) == max(n, self.stream.get(name, 0)) * per, name
            arr, view = kq.arena_alloc(shape, 1)
            self.arenas[name] = (arr, view)
            if self.pin and view.nbytes:
                self.pin_arena(view)
            if self.residency and view.nbytes:
                (self.wired, self.wire_failed) = (self.wired + 1, self.wire_failed) \
                    if kq.residency_insert(arr) else (self.wired, self.wire_failed + 1)
            self.hot[name], self.free[name] = OrderedDict(), list(range(n))
            if n and n >= dims[0]:      # an arena the size of the table is filled once, right here
                fd = self.fds[self.ranges[name][0]]
                got = os.preadv(fd, [view[: dims[0] * per]], self.ranges[name][1])
                assert got == dims[0] * per, (name, got)
                self.bytes_read += got
                self.hot[name] = OrderedDict((e, e) for e in range(dims[0]))
                self.free[name] = list(range(dims[0], n))

    @contextlib.contextmanager
    def bucket(self, name):
        """Wall-clock time in one phase of a streamed-leaf call, summed over the run.

        Buckets are DISJOINT: a bucket reports only the time inside it that was not spent in a
        bucket nested inside it (the read batch runs inside the LRU pass), so the ledger's columns
        add up to the token instead of counting the reads twice."""
        frame = [name, time.perf_counter(), 0.0]
        self._stack.append(frame)
        yield
        d = time.perf_counter() - frame[1] - frame[2]
        self.t[name] += d
        self.pt[self.phase][name] += d
        self._stack.pop()
        if self._stack:
            self._stack[-1][2] += d

    def padd(self, key, n=1):
        """Count something in the current phase (the ledger's per-token denominators)."""
        self.p[self.phase][key] += n

    def host_ids(self, indices):
        """This call's expert ids, on the host -- once per layer, not once per leaf.

        mlx-vlm hands the SAME indices array to all three projections, so the first caller's
        drain answers for the layer: 41 pipeline breaks a token instead of 123. Keyed by object
        identity, with the array kept alive in the memo, so a hit is the same values by
        construction -- a layer whose leaves get different arrays simply misses and drains."""
        if self.ids_memo and self.idmemo is not None and self.idmemo[0] is indices:
            self.memo += 1
            self.padd("memo")
            return self.idmemo[1]
        self.memo_miss += 1
        self.padd("drains")
        ids = mx.array(indices).reshape(-1).tolist()
        if self.ids_memo:
            self.idmemo = (indices, ids)
        return ids

    def ledger(self, phases: list) -> None:
        """The per-token ledger, phase by phase -- prefill and decode are different costs and
        averaging them hides both. Columns are ms per token and they add up to the token:

          gpu+engine  time the host spent outside the leaf (the GPU's own work, and the engine)
          disk wait   the wall clock a call's read batch took -- the only true disk number here
          cache mgmt  the LRU's own book: hash, dict, eviction, the pool's join
          host trip   the drain: waiting for the GPU to hand over the ids the LRU needs
          enqueue     building the mlx nodes and handing them back to the graph

        The disk line reports the aggregate rate the lanes actually delivered and the parallelism
        they achieved (sum of per-read times over the batch wall) -- flat per-read latency across
        lane counts is the docs' finding, and this is the counter that shows it. The host line is
        the one the micro prices at ~120-160 us a break: `breaks/token` is what the cache cannot
        shrink, and the reason full residency wins.
        """
        for phase, tokens, wall, faults in phases:
            if not tokens or self.p[phase]["calls"] + self.p[phase]["resolves"] == 0:
                continue
            p, pt = self.p[phase], self.pt[phase]
            # the buckets are disjoint (see bucket()), so the leaf's own bookkeeping is its own
            # column and the five of them are the leaf path; `elsewhere` is the rest of the token
            leaf = pt["leaf"]
            disk, lru, sync_, enq = pt["readwall"], pt["lru"], pt["sync"], pt["enqueue"]
            t = leaf + disk + lru + sync_ + enq
            out = wall - t
            ms = 1e3 / tokens
            calls = p["calls"] or 1
            reads, rb = p["reads"], p["read_bytes"]
            hits, misses = p["hits"], p["misses"]
            rate = 100.0 * hits / (hits + misses) if hits + misses else 0.0
            agg = rb / disk / 1e6 if disk else 0.0            # MB/s delivered, aggregate
            para = (p["read_s"] / disk) if disk else 0.0     # lanes actually busy
            print(f"ledger {phase}: {tokens} tokens in {wall:.2f}s ({tokens/wall:.1f} tok/s)",
                  file=sys.stderr)
            # the columns are ATTRIBUTION, not a partition: a compiled call runs on MLX's spot
            # (one command buffer per call), so the gather's GPU time is charged to submit and then
            # waited for again at the next drain. The wall row is the truth; the columns say where.
            print(f"  wall {wall*ms:.1f} ms/token, attributed {t*ms:.1f} ms: "
                  f"host-trip {sync_*ms:.1f} disk {disk*ms:.1f} "
                  f"cache {lru*ms:.1f} leaf-book {leaf*ms:.1f} submit {enq*ms:.1f}", file=sys.stderr)
            print(f"  disk: {reads/tokens:.1f} reads/token {rb/tokens/1e6:.1f} MB/token, "
                  f"{agg:.0f} MB/s delivered, {(p['read_s']/reads*1e6) if reads else 0:.0f} us/read, "
                  f"{para:.1f} of {self.threads} lanes busy", file=sys.stderr)
            print(f"  cache: {rate:.1f}% hit ({hits/tokens:.0f} hits {misses/tokens:.0f} misses "
                  f"{p['evictions']/tokens:.0f} evicted/token), {p['resolves']/tokens:.0f} resolves, "
                  f"{p['distinct']/tokens:.0f} distinct/token, {p['fits']/tokens:.1f} fits", file=sys.stderr)
            print(f"  gpu: {p['gathers']/tokens:.0f} gathers/token, "
                  f"{(p['rows']/p['gathers']) if p['gathers'] else 0:.1f} rows/gather, "
                  f"no-host fast path {100.0*p['fast']/calls:.0f}% of calls", file=sys.stderr)
            br = p["drains"]
            print(f"  host: {br/tokens:.0f} breaks/token, memo "
                  f"{p['memo']/(p['memo']+br)*100 if (p['memo']+br) else 0:.0f}% "
                  f"({p['memo']/tokens:.0f} saved/token), {(sync_+enq)/br*1e6 if br else 0:.0f} "
                  f"us per break (incl. the GPU work the drain waits for), {calls/tokens:.0f} leaf calls, "
                  f"faults {(faults[0]/tokens):.0f} min {(faults[1]/tokens):.0f} maj", file=sys.stderr)

    def wire(self):
        """Commit the residency set once, after every arena is inserted."""
        return bool(self.residency and self.wired) and bool(kq.residency_commit())

    def pin_arena(self, view):
        """mlock one arena. A pinned arena cannot be reclaimed, so the reader's writes and the
        GPU's reads stop paying a fault per page -- measured: 20 faults/read unpinned, 0 pinned."""
        import numpy as np       # load-time only; the address comes back off the buffer itself
        base = np.frombuffer(view, dtype=np.uint8).ctypes.data
        if _libc.mlock(ctypes.c_void_p(base), ctypes.c_size_t(view.nbytes)) == 0:
            self.pinned += 1
        else:
            self.pin_failed += 1

    def budgets(self) -> dict:
        """Bytes each streamed tensor may keep: the n-gram table answers to --ple-cache-gb and the
        rest to --moe-cache-gb. A tensor with no budget gets no arena -- every lookup reads."""
        return {n: (self.ple_budget if n.endswith("per_layer_token_embd.weight")
                    else self.moe_budget) * 1e9 for n in self.tensors}

    def allocate(self) -> dict:
        return allocate_slots({n: (d[1][0], d[2]) for n, d in self.tensors.items()},
                              self.budgets(), self.min_slots)

    def slots_for(self, name, ids) -> list:
        """Engine ids -> arena slots, in the order asked. Whole-call, so eviction can skip what
        this call is about to use, and distinct, because a call routes to the same hot expert
        from several rows all the time -- resolving it once is the difference between one read
        and fifteen."""
        if name in self.stream:                       # no cache: every lookup is a read
            self.resolves += 1
            self.padd("resolves")
            want = [int(i) for i in (ids.tolist() if hasattr(ids, "tolist") else ids)]
            assert len(want) <= self.stream[name], f"{name}: {len(want)} rows in a staged arena"
            self.miss += len(want)
            self.read_many([(name, e, i) for i, e in enumerate(want)])
            return list(range(len(want)))             # slot == position in the call
        self.resolves += 1
        self.padd("resolves")
        want = list(dict.fromkeys(int(i) for i in (ids.tolist() if hasattr(ids, "tolist") else ids)))
        self.padd("distinct", len(want))
        group = self.group[name] if self.layer_resolve else [name]
        if len(want) > min(self.slots[n] for n in group):
            group = [name]    # a set one arena fits can overflow a sibling's smaller one
        self.read_many([job for n in group for job in self.reserve(n, want)])
        hot = self.hot[name]
        return [hot[int(i)] for i in (ids.tolist() if hasattr(ids, "tolist") else ids)]

    def reserve(self, name, want) -> list:
        """One tensor's LRU pass over a call's distinct experts: hits move to the end of the
        LRU, misses get a slot and come back as read jobs."""
        hot, free, jobs = self.hot[name], self.free[name], []
        assert len(want) <= len(hot) + len(free), \
            f"{name}: {len(want)} distinct in a {len(hot) + len(free)}-slot arena"
        for e in want:
            if e in hot:
                hot.move_to_end(e)                    # the Zipf head should stay put
                self.hit += 1
                self.padd("hits")
                continue
            if free:
                slot = free.pop(0)
            else:
                victim = next((k for k in hot if k not in want), None)
                assert victim is not None, f"{name}: nothing to evict that this call wants"
                slot = hot.pop(victim)                # the victim's slot is the room
                self.evict += 1
                self.padd("evictions")
            jobs.append((name, e, slot))
            hot[e] = slot
            self.miss += 1
            self.padd("misses")
        return jobs

    def read_many(self, jobs):
        """A call's misses, read concurrently. Lanes are the only queue depth there is (macOS
        has no io_uring; pread releases the GIL, so threads are the lanes)."""
        if not jobs:
            return
        with self.bucket("readwall"):
            if self.pool is None or len(jobs) == 1:
                for job in jobs:
                    self.read(*job)
                return
            list(self.pool.map(lambda job: self.read(*job), jobs))

    def read(self, name, expert, slot):
        """One row's byte range, off the file, into the slot that holds it. The memoryview is
        the whole allocation seen as bytes -- the array is the same memory seen as the arena."""
        _, view = self.arenas[name]
        shard, off, _ = self.ranges[name][:3]
        per = self.tensors[name][2]
        start = time.perf_counter()
        got = os.preadv(self.fds[shard], [view[slot * per:(slot + 1) * per]], off + expert * per)
        d = time.perf_counter() - start
        self.read_s += d
        self.reads += 1
        self.padd("reads", 1)
        self.padd("read_s", d)
        self.padd("read_bytes", got)
        self.bytes_read += got
        assert got == per, (name, expert, got, per)
        self.check(name, expert, slot, shard, off, per)

    def check(self, name, expert, slot, shard, off, per):
        """--verify: the arena's bytes for a row against a fresh pread of the same range, and a
        running digest per leaf so two cache configurations can be diffed line for line. The arena
        is the only copy the gather sees, so this is the check that says it read the right bytes."""
        if not VERIFY or self.seen.get(name, 0) >= VERIFY:
            return
        self.seen[name] = self.seen.get(name, 0) + 1
        digest, first, bad = self.verified.get(name, (hashlib.sha256(), expert, 0))
        want = os.pread(self.fds[shard], per, off + expert * per)
        got = bytes(self.arenas[name][1][slot * per:(slot + 1) * per])
        if want != got:
            bad += 1
        digest.update(got)
        self.verified[name] = (digest, first, bad)

    def resident_bytes(self) -> int:
        # what the arenas actually hold, staged ones included -- the same arithmetic the plan does,
        # so the two cannot disagree about what a run costs
        return sum(self.tensors[n][2] * max(len(self.hot[n]) + len(self.free[n]),
                                            self.stream.get(n, 0))
                   for n in self.tensors)


# flow's own MLX work: the whole GPU side of one streamed-leaf call, arrays in and array out,
# no numpy and no host round trip inside, so compile can own it. Built once, at import -- every
# leaf calls it with its own arrays, so one graph serves the whole model.
def gather(x, slots, weight, scales, bias, codec):
    y = kq.gather_qmm(x, weight, scales, codec, rhs_indices=slots, transpose=True)
    if bias is not None:
        y = y + mx.expand_dims(bias[slots], -2)
    return y


GATHER = mx.compile(gather)     # mlx-vlm compiles its own; this one is flow's


class ReorderedKQuantLinear(KQuantLinear):
    """A kquant leaf that keeps the file's own wire bytes and applies the converter's reorder to
    the activation instead of to the weight.

    A reorder is a permutation, and on a quantized tensor a permuted axis costs a gather: a copy
    the size of the tensor, of bytes the leaf only reads through anyway. So the leaf keeps its
    bytes and moves the permutation to what the matmul multiplies them by -- on the row axis it
    permutes its output (the same dot products, delivered in the model's order), on the packed axis
    its input (the inverse permutation, so every block still meets the column it was quantized
    against). The weights are the file's, exactly; nothing is dequantized, nothing copied, and the
    matmul is mlx-kquant's own, reading the wire.

    A leaf that permutes its rows cannot have a bias -- the bias would take the permutation with it,
    and that is the mapping's job, not the leaf's. None of the architectures that reorder carry one
    on these landings.
    """

    def __init__(self, in_dims, out_dims, bias, codec, perm_x=None, perm_y=None):
        super().__init__(in_dims, out_dims, bias, codec)
        # private, so the permutation stays out of the module's parameters -- load_weights would
        # look for a tensor to put there
        self._perm_x = mx.array(perm_x, dtype=mx.int32) if perm_x is not None else None
        self._perm_y = mx.array(perm_y, dtype=mx.int32) if perm_y is not None else None

    def __call__(self, x, lora=None):
        if self._perm_x is not None:
            x = mx.take(x, self._perm_x, axis=-1)
        y = super().__call__(x, lora)
        return y if self._perm_y is None else mx.take(y, self._perm_y, axis=-1)


def install_reordered(model, perms) -> int:
    """Swap the leaves whose reorder the wire cannot do for the permuted ones -- the weight stays
    mlx-kquant's own view of the file and the permutation runs on the activation. ``perms`` maps a
    leaf's path to ``(out_dims, in_dims, codec, perm_x, perm_y)``, the same shape the other leaf
    swaps key on; run it after mlx-kquant's installer, which builds the leaf this one replaces."""
    n = [0]

    def replace(path, module):
        if f"{path}.weight" not in perms:
            return module
        n[0] += 1
        out_dims, in_dims, codec, perm_x, perm_y = perms[f"{path}.weight"]
        assert perm_y is None or "bias" not in module, f"{path}: a permuted leaf cannot have a bias"
        return ReorderedKQuantLinear(in_dims, out_dims, "bias" in module, codec, perm_x, perm_y)

    leaves = tree_map_with_path(replace, model.leaf_modules(), is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return n[0]


class StreamingSwitch(KQuantSwitchLinear):
    """mlx-kquant's switch leaf with the file replaced by an arena.

    The call contract is the engine's (mlx-vlm's SwitchGLU hands the leaf ``x`` and its per-row
    expert ids, sorted when it has enough rows to have sorted them): rows of ``x`` correspond
    one-to-one with rows of ``indices``, so resolving the ids to slots and keeping everything in
    the same order is the whole job. When the arena *is* the whole table nothing needs the host
    and the leaf is mlx-kquant's again.
    """

    def __init__(self, n_experts, out_dims, in_dims, bias, codec, store, name):
        super().__init__(n_experts, out_dims, in_dims, bias, codec)
        self.store, self.tname, self.table = store, name, n_experts
        self.weight, self.view = store.arenas[name]
        self.arena = self.weight.shape[0]

    def __call__(self, x, indices, sorted_indices=False, x_rows=None):
        if self.table <= self.arena:            # the arena is the whole table: no host
            self.store.ncalls += 1
            self.store.nfast += 1
            self.store.padd("calls")
            self.store.padd("fast")
            self.store.padd("gathers")
            self.store.padd("rows", n_rows(indices))
            return super().__call__(x, indices, sorted_indices, x_rows)
        self.store.ncalls += 1
        self.store.padd("calls")
        self.store.padd("gathers")
        self.store.padd("rows", n_rows(indices))
        with self.store.bucket("leaf"):
            with self.store.bucket("sync"):
                ids = self.store.host_ids(indices)   # the sync; the LRU needs them
            if len(set(ids)) > self.arena:
                self.store.nfits += 1
                self.store.padd("fits")
                return self.in_fits(x, ids, x, x_rows)   # more experts than the arena holds
            with self.store.bucket("lru"):
                slots_list = self.store.slots_for(self.tname, ids)
            with self.store.bucket("enqueue"):
                shape = indices.shape if hasattr(indices, "shape") else mx.array(indices).shape
                slots = mx.array(slots_list, dtype=mx.uint32).reshape(shape)
        # the slots are in the incoming rows' order, which is not sorted, so the plain per-row
        # gather path is the honest one, at prefill sizes as at decode
        if x_rows is not None:
            x = mx.take(x.reshape(-1, x.shape[-1]), mx.array(x_rows).reshape(-1), axis=0)[:, None, :]
        with self.store.bucket("enqueue"):
            return GATHER(x, slots, self.weight, self.scales, self.get("bias"), self.kquant_type)

    def in_fits(self, x, ids, indices, x_rows):
        """The call routes to more experts than the arena holds -- an unchunked prefill does --
        so run it in fits: at most an arena's worth of experts at a time, reading each one as its
        group comes up. The bytes read are the same; only the batching changes, and the rows stay
        in the order the call asked for."""
        shape = mx.array(indices).shape
        xflat = x.reshape(-1, x.shape[-1])
        if x_rows is not None:
            xflat = mx.take(xflat, mx.array(x_rows).reshape(-1), axis=0)
        # which activation row each pair uses: one per pair when the call handed us sorted rows,
        # one per token broadcast over its experts otherwise
        paired = xflat.shape[0] == len(ids)
        pair_row = list(range(len(ids))) if paired else [
            i for i in range(xflat.shape[0]) for _ in range(len(ids) // xflat.shape[0])]
        fits, seen, cur = [], [], []
        for p, e in enumerate(ids):
            if e not in seen:
                if len(seen) == self.arena:               # this fit is full: start one
                    fits.append((seen, cur))
                    seen, cur = [], []
                seen.append(int(e))
            cur.append(p)                                 # the pairs this fit answers
        if cur:
            fits.append((seen, cur))
        out = []
        for experts, pairs in fits:
            slots = dict(zip(experts, self.store.slots_for(self.tname, experts)))
            fit = GATHER(mx.take(xflat, mx.array([pair_row[p] for p in pairs]), axis=0)[:, None, :],
                         mx.array([slots[int(ids[p])] for p in pairs], dtype=mx.uint32),
                         self.weight, self.scales, self.get("bias"), self.kquant_type)
            # the next fit's reads overwrite the arena, so this fit's rows have to be off the
            # buffer before they happen -- mlx would otherwise run every fit against the last's
            mx.eval(fit)
            out.append(fit)
        y = out[0] if len(out) == 1 else mx.concatenate(out)
        return y.reshape((len(ids), 1, y.shape[-1]) if paired else tuple(shape) + (y.shape[-1],))


class StreamingEmbedding(KQuantEmbedding):
    """mlx-kquant's embedding leaf with the table replaced by an arena.

    The n-gram table is the one part of a checkpoint that is not a per-expert byte range: it is
    one huge tensor, and a token asks for a dozen rows of it. mlx-vlm keeps it sharded so a
    lookup touches only the shards its indices fall in, and hands the leaf its rows on the host
    -- so the rows are already off the graph here, and the store can read them. ``offset`` is
    this shard's place in the whole table, the only thing the leaf adds, since the store wants
    the tensor's own row numbers.
    """

    def __init__(self, num_embeddings, dims, codec, store, name, offset):
        super().__init__(num_embeddings, dims, codec)   # scales stay the placeholder:
        self.store, self.tname, self.offset = store, name, offset   # this codec keeps its scale
        self.weight, self.view = store.arenas[name]     # inside every wire block

    def __call__(self, x):
        rows = [self.offset + int(i) for i in mx.array(x).reshape(-1).tolist()]
        return super().__call__(mx.array(self.store.slots_for(self.tname, rows), dtype=mx.int32))


# ----------------------------------------------------------------------------------- tokenizer
def _raise(message):
    """The ``raise_exception`` global HF chat templates call."""
    raise ValueError(message)


def _strftime(format, *a, **kw):
    """The ``strftime`` global, called as ``strftime(format, date, utc=...)``."""
    import datetime

    date = a[0] if a else datetime.datetime.now()
    return date.strftime(format)


def tokenizer_of(paths):
    """``(tokenizer, tokenizer_config, ids)`` for a file, built by transformers' own GGUF builder
    -- fed the metadata the header walk read. The library's ``get_gguf_tokenizer`` is these lines
    plus a call to its own reader, and its reader is the thing that imports torch.
    """
    meta, _ = read_metadata(paths[0], ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"))
    grouped = {group: {name: meta[f"tokenizer.{key}"] for key, name in renames.items()
                       if f"tokenizer.{key}" in meta}
               for group, renames in GGUF_TOKENIZER_MAPPING.items()}
    arch, tokenizer, config = meta["general.architecture"], grouped["tokenizer"], \
        grouped["tokenizer_config"]
    if tokenizer.get("tokenizer_type") == "llama":
        # older files have no flag, and llama.cpp adds BOS to a sentencepiece vocabulary that
        # does not say otherwise
        config.setdefault("add_bos_token", True)
    elif tokenizer.get("tokenizer_type") == "gemma4":
        config["add_bos_token"] = False       # the reference tokenizer adds no BOS
    for name, key in (("bos_token", "bos_token_id"), ("eos_token", "eos_token_id"),
                      ("unk_token", "unknown_token_id"), ("pad_token", "padding_token_id")):
        tid = meta.get(f"tokenizer.ggml.{key}")
        config[name] = tokenizer["tokens"][tid] if tid is not None else None
    tok, _ = convert_gguf_tokenizer(arch, tokenizer)
    return tok, config, {k: meta.get(f"tokenizer.ggml.{k}") for k in
                         ("eos_token_id", "bos_token_id", "padding_token_id")}


class GGUFTokenizer:
    """transformers' builder's tokenizer behind the interface mlx-vlm asks its tokenizers for:
    ``get_vocab``, ``apply_chat_template``, ``encode``/``decode``, the special ids, and the
    HF-style ``__call__`` its input prep uses. Building the tokenizer is the library's; the
    renderer is jinja2 with the two globals the templates call, and the ids are the file's.
    """

    def __init__(self, tok, config, ids):
        self.tok, self.config = tok, config
        self.chat_template = config.get("chat_template")
        self.eos_token_id, self.bos_token_id, self.pad_token_id = (
            ids.get("eos_token_id"), ids.get("bos_token_id"), ids.get("padding_token_id"))
        self.eos_token, self.bos_token, self.pad_token = (None, None, None)
        self.all_special_ids = []
        self.tokenizer = self

    def get_vocab(self):
        return self.tok.get_vocab()

    def encode(self, text, add_special_tokens=True):
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids):
        return self.tok.decode(list(ids))

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        env = jinja2.Environment(undefined=jinja2.StrictUndefined)
        env.globals.update({"raise_exception": _raise, "strftime": _strftime})
        context = {"messages": messages, "tools": tools,
                   "add_generation_prompt": add_generation_prompt}
        context.update(kwargs)
        return env.from_string(self.chat_template).render(**context)

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True,
                            tokenize=True, **kwargs):
        out = self.render(messages, tools=tools, add_generation_prompt=add_generation_prompt,
                          **kwargs)
        return self.encode(out, add_special_tokens=False) if tokenize else out

    def __call__(self, prompts, add_special_tokens=True, padding=True, padding_side="left",
                 return_tensors="mlx", **kwargs):
        batch = prompts if isinstance(prompts, list) else [prompts]
        ids = [self.encode(p, add_special_tokens=add_special_tokens) for p in batch]
        width = max(len(i) for i in ids)
        pad = self.pad_token_id if self.pad_token_id is not None else self.eos_token_id
        rows, mask = [], []
        for i in ids:
            gap = [pad] * (width - len(i))
            rows.append(gap + i if padding_side == "left" else i + gap)
            mask.append([0] * (width - len(i)) + [1] * len(i)
                        if padding_side == "left" else [1] * len(i) + [0] * (width - len(i)))
        return SimpleNamespace(input_ids=mx.array(rows), attention_mask=mx.array(mask))


class Processor(TokenizerWrapper):
    """mlx-vlm's own wrapper, made callable: ``prepare_inputs`` calls the processor on the text,
    and ``__getattr__`` cannot forward a special method -- and it asks for ``.tokenizer``, which
    the wrapper would forward to the *backend* rather than to the tokenizer itself. Two lines of
    seam over the library's own class; everything else (encode, decode, apply_chat_template,
    pad/eos tokens, the streaming detokenizer) is mlx-vlm's.
    """

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)

    @property
    def tokenizer(self):
        return self._tokenizer


def install_streaming(model, store, by_path):
    """Swap the streamed leaves for arena-backed ones -- mlx-kquant's installer type-tests
    mlx-lm's classes and will not recognise mlx-vlm's, so this pass keys on the module path.
    ``by_path`` maps a leaf's path to ``(tensor, codec, shape, row_offset)``; the offset is a
    shard's place in a table the module tree keeps split up, and 0 for a whole tensor.

    With no store it is the same pass and the same reason, only the leaf is mlx-kquant's own:
    a resident leaf reading the file's wire bytes. That is what makes --no-stream the honest
    full-residency arm -- without it the switch leaves stay mlx-vlm's, and their affine-quant
    matmul reads kquant wire bytes as if they were affine-quant ones.
    """
    n = [0]       # mlx's tree utils flatten arrays, so the swap counts itself

    def replace(path, module):
        if f"{path}.weight" not in by_path:
            return module
        name, codec, shape, offset = by_path[f"{path}.weight"]
        shape = tuple(module.weight.shape) if shape is None else shape
        assert tuple(module.weight.shape) == shape, (path, module.weight.shape, shape)
        if isinstance(module, (KQuantLinear, KQuantEmbedding, KQuantSwitchLinear)):
            return module       # the installer already put a kquant leaf here
        n[0] += 1
        if store is None:       # resident: mlx-kquant's own leaf, path-keyed for the same reason
            return (KQuantEmbedding(shape[0], shape[1], codec) if len(shape) == 2 else
                    KQuantSwitchLinear(shape[0], shape[1], shape[2], "bias" in module, codec))
        if len(shape) == 2:     # a row-addressable table: an n-gram shard
            return StreamingEmbedding(shape[0], shape[1], codec, store, name, offset)
        return StreamingSwitch(shape[0], shape[1], shape[2], "bias" in module, codec,
                               store, name)

    leaves = tree_map_with_path(replace, model.leaf_modules(), is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return n[0]


# -------------------------------------------------------------------------------- the build
def plan_of(path: Path, ns) -> dict:
    """What loading would do, worked out from the headers alone -- no GPU, no arenas, no
    weights. This is what --plan prints and what the build itself runs on."""
    gguf = path.suffix == ".gguf"
    paths = shards(path) if gguf else [path]
    table = headers(paths) if gguf else {}
    arch = ""
    if gguf:
        meta, names = read_metadata(paths[0])
        arch = meta["general.architecture"]
        # the library builds the config wherever it can do it without torch -- its fast builders,
        # fed the metadata the header walk read. Where its config path needs torch, the
        # architecture is one this tool does not run yet.
        builder = GGUF_CONFIG_ARCHS.get(arch) or CONFIG_PATCH.get(arch)
        if not builder:
            raise SystemExit(f"config: transformers cannot build a {arch!r} config without torch"
                             " -- not supported yet")
        config, source = builder(meta, tuple(names)), "transformers' builder (torch-free)"
        if arch in CONFIG_PATCH:
            source = "flow's builder (the library has no torch-free one)"
        config = fill_hf_defaults(config)     # only the keys the file cannot state
    else:
        meta, names, source = {}, (), "the checkpoint's own config.json"
        config = AutoConfig.from_pretrained(str(path)).to_dict()
        table = {n: (0, 0, 0, tuple(int(x) for x in reversed(list(a.shape))), "mlx")
                 for wf in sorted(path.glob("*.safetensors"))
                 for n, a in mx.load(str(wf)).items()}
    # canonical HF: the arch's own defaults, the file's keys on top, then the arch-gated fix
    merged = {**AutoConfig.for_model(config.get("model_type", "")).to_dict(), **config}
    fix = CONFIG_FIX.get(arch) or CONFIG_FIX.get(config.get("model_type", ""))
    if fix:                     # arch-gated, never blanket: the same key is a scalar elsewhere
        merged, source = fix(merged), source + " + flow's fix"
    try:
        _, resolved = get_model_and_args(config=dict(merged))
    except (ValueError, KeyError, NotImplementedError, TypeError) as e:
        resolved = f"NOT SUPPORTED YET ({str(e)[:50]})"
    # the canonical checkpoint's config names the *wrapper* (model_type qwen3_5, with vision and a
    # nested text_config); transformers' builder names the text config it just built. mlx-vlm
    # chooses its module by model_type, so the canonical spelling is restored -- keyed by arch.
    resolved = MODULE.get(arch, resolved)
    mapping_ok = arch in NAME_TABLE or arch in MODEL_ARCH_NAMES
    stream = sorted(n for n, t in table.items()
                    if t[4] in CODEC_GEOMETRY and n.endswith(ns.stream_glob))
    ple = sorted(n for n, t in table.items()
                 if t[4] in CODEC_GEOMETRY and n.endswith(ns.ple_glob))
    if ns.no_stream:
        stream = ple = []
    if ns.no_ple:
        ple = []
        merged["ple_layer_ids"] = []
    return {"gguf": gguf, "paths": paths, "names": names, "table": table, "arch": arch,
            "config": merged,
            "config_source": source, "mlx_model": resolved, "generic_map": not mapping_ok,
            "stream_moe": stream, "stream_ple": ple,
            "resident": sum(t[2] for n, t in table.items() if n not in stream and n not in ple)}


def print_plan(plan, ns):
    # every diagnostic goes to stderr; stdout is the model's answer and nothing else
    emit = lambda *a, **k: print(*a, file=sys.stderr, **k)  # noqa: E731
    g = lambda k, d=None: plan["config"].get(k, d)  # noqa: E731
    gb = lambda n: human_bytes(n)  # noqa: E731
    parts = plan["paths"]
    emit(f"files      {len(parts)}: " + ", ".join(p.name for p in parts))
    emit(f"architecture {plan['arch'] or 'mlx checkpoint'}")
    emit(f"config     {plan['config_source']} -> mlx-vlm mlx_vlm.models.{plan['mlx_model']}")
    emit(f"model      {g('num_hidden_layers')} layers, hidden {g('hidden_size')}, "
          f"vocab {g('vocab_size')}, "
          f"{g('num_experts', 0)} experts x {g('num_experts_per_tok', 0)}/token")
    emit(f"tokenizer  {'transformers, fed the header walk' if plan['gguf'] else "the checkpoint's"}"
          f" -- the library's own path, in mlx-vlm's TokenizerWrapper")
    if plan["table"]:
        codecs = {}
        for _, (_, _, _, _, codec) in plan["table"].items():
            codecs[codec] = codecs.get(codec, 0) + 1
        emit(f"tensors    {len(plan['table'])}: " + ", ".join(
            f"{c} x{n}" for c, n in sorted(codecs.items(), key=lambda kv: -kv[1])))
    emit(f"name map   {"flow's table" if plan['arch'] in NAME_TABLE else "gguf-py's map"}"
          f", then the model's own sanitize() -- norms, conv layout, expert un-fusing")
    emit(f"\nresident   {gb(plan['resident'])}"
          f"{'' if plan['stream_moe'] or plan['stream_ple'] else ' -- everything, no store'}")
    arenas = 0
    for label, names, budget in (("MoE experts", plan["stream_moe"], ns.moe_cache_gb),
                                 ("PLE n-gram", plan["stream_ple"], ns.ple_cache_gb)):
        if not names:
            continue
        corpus = sum(plan["table"][n][2] for n in names)
        # the store's own allocator, so the plan and the run cannot disagree about the split
        capacity = {n: (plan["table"][n][3][0],
                        bytes_per_slot(plan["table"][n][4], plan["table"][n][3]))
                    for n in names}
        # the store's own floor, so the plan and the run cannot disagree: min_slots, but never
        # below two calls' worth of routings
        floor = max(ns.min_slots, 2 * int(g("num_experts_per_tok") or 1))
        slots = allocate_slots(capacity, {n: budget * 1e9 for n in names}, floor)
        # the store's own rule, one definition: the floor for a tensor whose slice is a whole
        # expert (a call routes top_k of them), a staged call's rows for one whose slice is a row
        rows = {n: (ns.stream_rows if math.prod(plan["table"][n][3][1:-1]) == 1 else 0)
                for n in names}
        arena = sum(max(slots[n], rows[n]) * capacity[n][1] for n in names)
        arenas += arena
        # one number per tensor is 144 numbers; say it once when they agree, and otherwise as a
        # histogram -- the shape of the split is the thing worth reading
        counts = {}
        for n in names:
            counts.setdefault(f"{max(slots[n], rows[n])}"
                              + (" staged" if rows[n] else ""), []).append(n)
        say = (f"{next(iter(counts))} slots each" if len(counts) == 1 else
               ", ".join(f"{k} x{len(v)}" for k, v in sorted(counts.items(), key=lambda kv: -len(kv[1]))))
        emit(f"streamed   {label}: {gb(corpus)} in {len(names)} tensors, budget {budget} GB -> "
              f"{gb(arena)} in {say}"
              + (" (full -- the whole corpus fits)"
                 if all(slots[n] == capacity[n][0] for n in names) else ""))
    # the whole resident set, against the limit mlx is running under: this is the line that says
    # whether a run fits, and it is printed before a single byte is asked for
    total = plan["resident"] + arenas
    limit = ns.memory_limit_gb * 1e9
    emit(f"budget     {gb(plan['resident'])} resident + {gb(arenas)} arenas = {gb(total)} "
          f"against a {gb(limit)} mlx limit -> {'fits' if total <= limit else 'OVER'}")
    emit(f"reorder    {'on for ' + ', '.join(sorted(REORDER_ARCHS)) if REORDER_ARCHS else 'off'}"
          f" (r={plan['config'].get('linear_num_value_heads', 1) // max(plan['config'].get('linear_num_key_heads') or 1, 1)})")
    emit(f"reads      {ns.threads} lanes, "
          f"{'F_NOCACHE + no readahead' if ns.nocache else 'page cache'}, "
          f"{'one resolve per layer' if ns.layer_resolve else 'one per projection'}")
    emit(f"compile    flow's own gather, built once (mlx-vlm compiles its own)")
    emit(f"run        temp {ns.temp} seed {ns.seed} ctx {ns.ctx_size} "
          f"max_tokens {ns.max_tokens} -- prints the plan and exits; add --run")


# ------------------------------------------------------------------------------- the loader
def load_gguf(paths, skip=()) -> tuple:
    """``(arrays, codecs)`` for a whole (possibly split) checkpoint: mlx-kquant's loader once
    per part, merged. ``skip`` names are the store's -- no array is built for them, only the
    shape and codec the header walk already gave. Metadata comes from the first part."""
    arrays, codecs = {}, {}
    for path in paths:
        a, c, _meta, _shapes = kq.load_gguf(str(path), True, [n for n in skip])
        arrays.update(a)
        codecs.update(c)
    return arrays, codecs


def weights_from_gguf(arrays, codecs, mapping, config, skip=()) -> tuple:
    """``({hf_path: array}, {hf_path: codec}, {hf_path: perm})``, the mapping's ops run in mlx on
    the file's own bytes. Nothing is dequantized and nothing stored is copied -- the arrays are mmap views and
    the ops are graph nodes on them. A reorder on a quantized tensor is not run on those bytes
    either (on the packed axis a column is part of a block, and on the row axis a gather is a
    copy), so the leaf applies it to the activation -- ``perm`` names the landings that need one.
    Only a codec with no matmul leaves the wire: it is decoded narrow, and its leaf stays stock.
    ``skip`` names are the store's -- they get no array here.

    A mapping can put more than one source tensor on one target (the fused pair, the stacked
    experts); those are grouped and joined in the order the mapping asks for.
    """
    weights, per_tensor, perms = {}, {}, {}
    sources = {}
    for name, (path, ops) in mapping.items():
        if name not in arrays or name in skip:
            continue
        sources.setdefault(path, []).append(name)
        # a quantized GGUF tensor is one tensor on the wire and two arrays in the loader: mlx-
        # kquant splits the block into the wire bytes and their scales, and its leaf wants both.
        # A tensor whose op needs values leaves the wire, so its leaf is stock and gets no scales.
        companion = f"{name.rsplit('.', 1)[0]}.scales"          # mlx-kquant's own spelling
        if companion in arrays and not needs_values(mapping[name][1], codecs.get(name)):
            weights[path[: -len(".weight")] + ".scales" if path.endswith(".weight")
                     else f"{path}.scales"] = arrays[companion]
    for path, group in sources.items():
        ops = mapping[group[0]][1]
        order = next((v for k, v in FUSED.items() if path.endswith(k)), None)
        if order:     # the module's row order, not the file's: [q | k], not whichever came first
            group = sorted(group, key=lambda n: order.index("." + n.split(".", 2)[2]))
        values = [arrays[n] for n in group]
        if any(needs_values(ops, codecs.get(n)) for n in group):
            # the one op that needs values: decoded no wider than the codec's own values are
            # (the gather-only codecs decode wide -- their scales can pass the float16 range),
            # and the leaf stays stock -- a kquant leaf wants the wire bytes it no longer has
            values = [kq.dequantize(v, arrays[f"{n.rsplit('.', 1)[0]}.scales"], codecs[n],
                      dtype=mx.bfloat16 if codecs[n] in GATHER_ONLY else mx.float16)
                      if n in codecs and codecs[n] in CODEC_GEOMETRY else v
                      for v, n in zip(values, group)]
        # a fused landing is rows: the module's Linear weight is [out, in] and the converter's
        # merge is torch.cat([...], dim=0) -- q's rows, then k's
        value = values[0] if len(values) == 1 else mx.concatenate(values, axis=0)
        quantized = any(codecs.get(n) for n in group)
        for n in group:             # the codec, when the leaf stays on the wire
            if codecs.get(n) and not needs_values(ops, codecs[n]):
                per_tensor[path if path.endswith(".weight") else f"{path}.weight"] = codecs[n]
        # a quantized landing that needs a reorder keeps its bytes and permutes the activation
        # instead: the row axis is the leaf's output, the packed axis its input -- and the input
        # takes the inverse, so every block still meets the column it was quantized against
        op = next((o for o in ops if o[0] == "reorder"), None)
        if op is not None and quantized and not needs_values(ops, codecs[group[0]]):
            idx = reorder_index(op)
            if op[1]:   # read from the other side of the matmul, it is its own inverse
                perms[path] = (value.shape[0], logical_in(codecs[group[0]], value.shape[-1]),
                               codecs[group[0]], sorted(range(len(idx)), key=idx.__getitem__), None)
            else:
                perms[path] = (value.shape[0], logical_in(codecs[group[0]], value.shape[-1]),
                               codecs[group[0]], None, idx)
        # a quantized tensor's wire bytes go in as they are -- the leaf decodes them, so this
        # stays a graph node on an mmap view rather than a copy
        weights[path] = run_ops(value, ops, config, quantized=quantized) if ops else value
    return weights, per_tensor, perms


# ---------------------------------------------------------------------------- the model tree
def build_tree(plan):
    """mlx-vlm's own path, step for step -- its registry, its config dataclass, its module-config
    update, its Model. This is what its load() does for a checkpoint directory, so any architecture
    mlx-vlm runs, flow runs. mlx allocates nothing here: every leaf is a graph node until it runs."""
    mod = importlib.import_module(f"mlx_vlm.models.{plan['mlx_model']}")
    # mlx-vlm wants the config NESTED under text_config (config.setdefault("text_config", ...) then
    # update_module_configs). Fed flat, the wrapper dataclass finds an empty text_config and
    # silently uses its own defaults -- another checkpoint's head counts -- which is what made the
    # shapes disagree with the file.
    if hasattr(mod, "TextConfig") and hasattr(mod, "VisionConfig"):
        # the wrapper arch: mlx-vlm's own dataclasses, assembled the way its load does -- the text
        # config from the file, the vision tower left lazy (a GGUF carries no vision weights), and
        # an MLX checkpoint's config.json IS the wrapper (nested text_config and vision_config)
        config = mod.ModelConfig.from_dict({
            "model_type": plan["arch"] or plan["config"]["model_type"],
            "text_config": mod.TextConfig.from_dict(
                plan["config"].get("text_config") or plan["config"]),
            "vision_config": mod.VisionConfig.from_dict(
                plan["config"].get("vision_config") or {})})
    else:
        nested = ({**plan["config"], "text_config": plan["config"], "vision_config": {}}
                  if plan["gguf"] else plan["config"])
        config = mod.ModelConfig.from_dict(dict(nested))
        config = update_module_configs(
            config, mod, dict(nested),
            ["text", "vision", "perceiver", "projector", "audio"])
    return mod, config, mod.Model(config)


# The shape the tree is entitled to expect for a name, once the ops have had their say: the conv
# layout gets its trailing 1, the flat router gets its leading 1, and a fused landing is the
# sources' rows joined. A reorder is a permutation, so it changes nothing.
def want_shape(plan, group, ops):
    shape = list(plan["table"][group[0]][3])
    for op, *_ in ops:
        if op == "reshape_last" and len(shape) == 2:
            shape.append(1)
        if op == "reshape_row" and len(shape) == 1:
            shape.insert(0, 1)
    if len(group) > 1:
        shape[0] = sum(plan["table"][n][3][0] for n in group)
    return tuple(shape)


def check_map(plan, model):
    """The table checked against the tree it built, with no weights and no GPU: does every name in
    the file land on a parameter the tree has, at the shape the file says, after the model's own
    sanitize has had its hop? And do the n-gram hash constants the tree derives agree with the ones
    the file carries -- the one part of this architecture that is derived in the library and data
    in the file. Cheap enough to run before loading anything."""
    emit = lambda *a: print(*a, file=sys.stderr)    # noqa: E731
    mapping = name_map(plan["paths"], plan["config"], plan["arch"])
    params = dict(tree_flatten(model.parameters()))
    sanitize = model.sanitize if hasattr(model, "sanitize") else lambda w: w
    groups = {}
    for name in plan["table"]:
        groups.setdefault(mapping[name][0], []).append(name)
    renamed = {p: next(iter(sanitize({p: mx.zeros(1)})), p) for p in sorted(groups)}
    lost, bad, ok = [], [], 0
    for path, group in sorted(groups.items()):
        key = renamed[path]
        ops = mapping[group[0]][1]
        if key.startswith("mtp."):            # tensors the base model has no module for
            continue
        if name in plan["stream_ple"]:         # one tensor, many leaves: checked below
            continue
        shape = want_shape(plan, group, ops)
        if key not in params:
            lost.append(f"{group[0]} -> {key}")
        elif tuple(params[key].shape) != shape:
            bad.append(f"{group[0]} -> {key}: tree {tuple(params[key].shape)}, file {shape}")
        else:
            ok += 1
    emit(f"map      {len(plan['table'])} names, {len(groups)} landings: "
          f"{ok} match, {len(bad)} shape, {len(lost)} no module")
    for line in (bad + lost)[:6]:
        emit(f"         {GRAY}{{}}{RESET}".format(line))
    # the n-gram hashing: the library derives it, the file states it, and they must agree exactly
    ngram(plan)


def ngram(plan):
    """The n-gram hashing configuration, checked against what the checkpoint carries as data: the
    per-head vocabularies, the offsets and the hash multipliers are *derived* numbers in mlx-vlm and
    *data* in the file. If they agree the whole hashing configuration is right; if they do not,
    nothing downstream is. mlx-vlm's own functions, called directly -- no torch, no weights."""
    emit = lambda *a: print(*a, file=sys.stderr)    # noqa: E731
    meta, _ = read_metadata(plan["paths"][0])
    prefix = plan["arch"]
    if f"{prefix}.ple.head_vocab_sizes" not in meta:
        return
    from mlx_vlm.models.qwen4_exp.language import _build_layer_multipliers, _find_nth_prime_after
    cfg = plan["config"]
    stated = lambda key: [int(x) for x in meta[f"{prefix}.ple.{key}"]]  # noqa: E731
    heads = len(stated("head_vocab_sizes"))
    base = cfg["ngram_vocab_size_base"] - 1           # the file's list is the n-th prime after it
    for key, mine in (("head_vocab_sizes", [_find_nth_prime_after(base, h + 1)
                                            for h in range(heads)]),
                      ("head_offsets", [sum(stated("head_vocab_sizes")[:h])
                                       for h in range(heads)]),
                      ("layer_multipliers", list(_build_layer_multipliers(
                          cfg["vocab_size"], cfg["ngram_size"], 0, cfg["seed"])))):
        agree = mine == stated(key)
        emit(f"ngram    {key:20s} tree {mine[:3]}{'...' if len(mine) > 3 else ''} "
              f"file {stated(key)[:3]}... -> {'agree' if agree else 'DISAGREE'}")
    for name in plan["stream_ple"]:
        rows, parts = plan["table"][name][3][0], cfg["split_ngram_parts"]
        base, remainder = divmod(rows, parts)
        sizes = [base + (1 if i < remainder else 0) for i in range(parts)]
        emit(f"ngram    {'leaf shards':16s} {parts} x {sizes[0]} rows = {sum(sizes)} "
              f"{'==' if sum(sizes) == rows else '!='} the file's {rows} rows")


# ------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools/flow-poc.py",
                                 description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="a GGUF (or its first part), or an MLX checkpoint directory")
    ap.add_argument("prompt", nargs="?", default="Tell me a short story")
    ap.add_argument("--ctx-size", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=265)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--moe-cache-gb", type=float, default=1.0,
                    help="byte budget for the expert arenas, capped at full residency")
    ap.add_argument("--ple-cache-gb", type=float, default=0.0,
                    help="byte budget for the n-gram table; 0 reads every lookup off the file")
    ap.add_argument("--threads", type=int, default=8, help="I/O lanes for the store's reads")
    ap.add_argument("--plan", action="store_true",
                    help="print the plan and exit -- headers only, nothing loaded, no GPU")
    ap.add_argument("--check", action="store_true",
                    help="build the tree, check the name map and the n-gram constants, exit")
    ap.add_argument("--run", action="store_true", help="actually run the model")
    # cross-validation and A/B levers
    ap.add_argument("--top-k", type=int, default=1)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--chat-template", default="auto", help="auto, off (raw prompt), or a file")
    ap.add_argument("--no-stream", action="store_true", help="load everything resident")
    ap.add_argument("--no-ple", action="store_true", help="build with no PLE module (the ablation)")
    ap.add_argument("--stream-glob", default="_exps.weight", help="which names are the experts")
    ap.add_argument("--ple-glob", default="per_layer_token_embd.weight",
                    help="which name is the n-gram table")
    ap.add_argument("--nocache", action="store_true",
                    help="F_NOCACHE + no readahead: the arena is the cache, not the page cache")
    ap.add_argument("--no-layer-resolve", dest="layer_resolve", action="store_false", default=True,
                    help="resolve each projection on its own (the A/B) instead of once per layer")
    ap.add_argument("--min-slots", type=int, default=16, help="arena floor when the budget runs out")
    ap.add_argument("--stream-rows", type=int, default=8192,
                    help="rows staged by a no-cache tensor: the biggest lookup one call can make")
    ap.add_argument("--reorder", default="",
                    help="architectures whose v-side reorder runs, comma separated (the A/B). "
                         "Default is the table: qwen35, qwen35moe, qwen4exp -- the converter's "
                         "qwen4exp class inherits the same reorder base qwen35's does")
    ap.add_argument("--memory-limit-gb", type=float, default=16,
                    help="mlx's memory limit, set before anything allocates; the plan budgets "
                         "against it (0 leaves mlx's own, ~2/3 of RAM)")
    ap.add_argument("--residency", action="store_true", default=True,
                    help="put the arenas in mlx-kquant's residency set (the GPU side of "
                         "arena_alloc + mlock); the default, --no-residency is the A/B")
    ap.add_argument("--no-residency", dest="residency", action="store_false",
                    help="leave the arenas out of the residency set")
    ap.add_argument("--pin", action="store_true", default=True,
                    help="mlock the arenas (mlx-kquant's feeder design: arena_alloc + mlock); "
                         "the default, --no-pin is the A/B")
    ap.add_argument("--no-pin", dest="pin", action="store_false",
                    help="let the kernel reclaim the arenas")
    ap.add_argument("--ids-memo", action="store_true", default=True,
                    help="cross the ids to the host once per layer, not once per leaf "
                         "(mlx-vlm hands the same array to all three projections); the default")
    ap.add_argument("--no-ids-memo", dest="ids_memo", action="store_false",
                    help="drain the pipeline at every leaf (the A/B)")
    ap.add_argument("--verify", type=int, default=0,
                    help="cross-check N streamed rows per leaf against the file, and digest them")
    ap.add_argument("--guard", type=int, default=10240,
                    help="RSS ceiling in MB; shouts on stderr, never kills")
    ns = ap.parse_args(list(argv) if argv is not None else None)

    global VERIFY
    VERIFY = ns.verify
    if ns.reorder:
        REORDER_ARCHS.clear()
        REORDER_ARCHS.update(a.strip() for a in ns.reorder.split(",") if a.strip())
    if ns.memory_limit_gb:
        mx.set_memory_limit(int(ns.memory_limit_gb * 1e9))
    tick("imports")
    path = Path(ns.model).expanduser()
    plan = plan_of(path, ns)
    if ns.seed is not None:
        mx.random.seed(ns.seed)
    tick("headers + config")
    print_plan(plan, ns)
    mod, config, model = build_tree(plan)
    tick("model tree")
    if ns.check:
        check_map(plan, model)
        return 0
    if not ns.run:
        return 0

    # the tokenizer: the library's, in mlx-vlm's wrapper
    tok = (GGUFTokenizer(*tokenizer_of(plan["paths"])) if plan["gguf"]
           else AutoTokenizer.from_pretrained(str(path)))
    if ns.chat_template != "auto":
        tok.chat_template = None if ns.chat_template == "off" else Path(ns.chat_template).read_text()
    # mlx-vlm's generate asks the processor for its stopping criteria; the library's tokenizer
    # knows the end token (it read it from the file) but does not carry the criteria object
    from mlx_vlm.utils import StoppingCriteria, load_model_weights
    if getattr(tok, "eos_token_id", None) is not None:
        tok.stopping_criteria = StoppingCriteria([tok.eos_token_id], tokenizer=tok)
    tick("tokenizer")

    # the name map, once: the library's mapping for the arch (plus flow's patch), and mlx-vlm's
    # own sanitize for the last hop -- the loader, the leaf swap and the store all ask it the same
    # question, so they cannot disagree about where a tensor lands
    mapping = name_map(plan["paths"], plan["config"], plan["arch"]) if plan["gguf"] else {}
    tick("name map")

    # the store: only for what will not fit, and nothing at all for a model that needs none
    store, store_by_path = None, {}
    if plan["stream_moe"] or plan["stream_ple"]:
        tensors = {n: (plan["table"][n][4], plan["table"][n][3],
                       bytes_per_slot(plan["table"][n][4], plan["table"][n][3]))
                   for n in plan["stream_moe"] + plan["stream_ple"]}
        store = Store(plan["paths"], tensors, int(plan["config"].get("num_experts_per_tok") or 1),
                      ns.moe_cache_gb, ns.ple_cache_gb, ns.threads, ns.nocache,
                      ns.layer_resolve, ns.min_slots, ns.stream_rows, ns.pin, ns.residency,
                      ns.ids_memo)
        for n in plan["stream_moe"] + plan["stream_ple"]:
            store_by_path[mapping[n][0]] = (n, tensors[n][0], tensors[n][1], 0)
        # sanitize renames keys -- the store's leaves must be keyed the way the model names them
        # one tensor, many leaves: mlx-vlm splits the n-gram table into shards so a lookup touches
        # only the shards its indices fall in, and each leaf owns a slice of the rows -- so the
        # leaf is told where its slice starts and the store keeps the whole tensor's ranges
        if plan["stream_ple"]:
            name = plan["stream_ple"][0]
            # the tree's leaves are the shards themselves (mlx-vlm's ShardedEmbedding), so the
            # container is the path they all hang off, and the shard index is the part before
            # the parameter name
            container = next((p.rsplit(".shards.", 1)[0] for p, _ in tree_flatten(
                model.leaf_modules()) if ".ngram_embedding.shards." in p), None)
            assert container, "no ngram_embedding.shards container for the n-gram table"
            params = dict(tree_flatten(model.parameters()))
            leaves = sorted((p for p in params if p.startswith(container)),
                            key=lambda p: int(p.split(".")[-2]))
            run = 0
            for p in leaves:
                store_by_path[p] = (name, tensors[name][0], tuple(params[p].shape), run)
                run += params[p].shape[0]
            assert run == plan["table"][name][3][0], (run, plan["table"][name][3][0])
            store_by_path.pop(mapping[name][0], None)   # many leaves, not one
        print(f"store: {len(tensors)} arenas, {store.resident_bytes() / 1e9:.2f} GB resident"
              + (f", {store.pinned} pinned ({store.pin_failed} failed)" if ns.pin else "")
              + (f", {store.wired} wired ({store.wire_failed} failed)" if ns.residency else ""),
              file=sys.stderr)
        tick("store")

    # weights: mlx-kquant's loader for the resident set (skip = the store's), and mlx-vlm's own
    # sanitize for names, norms and conv layout -- the path its load takes for a directory
    if plan["gguf"]:
        arrays, codecs = load_gguf(plan["paths"],
                                   skip=plan["stream_moe"] + plan["stream_ple"])
        tick("load_gguf (mmap views)")
        weights, per_tensor, perms = weights_from_gguf(
            arrays, codecs, mapping, plan["config"],
            skip=set(plan["stream_moe"] + plan["stream_ple"]))
        tick("weight ops")
    else:
        weights, per_tensor, perms = {}, {}, {}
        for wf in sorted(path.glob("*.safetensors")):
            weights.update(mx.load(str(wf)))
    # mlx-vlm's own sanitize: norms, conv layout, expert un-fusing, tied heads. It renames keys,
    # so run it on the values that go in AND on the keys the leaf swap needs -- the same call, so
    # the two cannot disagree -- and only then do the bytes go in.
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
        # the same call on the keys the two leaf swaps are keyed on -- sanitize renames
        # (model.* -> language_model.model.* on a wrapper arch), so ask it one key at a time and
        # keep the answer, rather than looking an original up in a dict of renamed keys
        rename = {p: next(iter(model.sanitize({p: mx.zeros(1)})), p) for p in
                  sorted(set(per_tensor) | set(store_by_path) | set(perms))}
        per_tensor = {rename.get(p, p): c for p, c in per_tensor.items()}
        store_by_path = {rename.get(p, p): v for p, v in store_by_path.items()}
        perms = {rename.get(p, p): v for p, v in perms.items()}
    # mlx-kquant's installer keys on "<module path>.weight" (its own loader normalizes the bare
    # paths in a checkpoint's config to that) -- which is exactly the shape these keys are in
    n_kq = install_kquant_modules(model, {(p if p.endswith(".weight") else f"{p}.weight"): c
                                          for p, c in per_tensor.items()})

    n_perm = install_reordered(model, perms) if perms else 0
    if not store:       # --no-stream: no arenas, so key the pass off the weights themselves
        store_by_path = {p: ("", c, None, 0) for p, c in per_tensor.items()}
    n_stream = install_streaming(model, store, store_by_path) if store else \
        install_streaming(model, None, store_by_path)   # --no-stream: resident kquant leaves
    tick("sanitize + install")
    if plan["gguf"]:
        model.load_weights(list(weights.items()), strict=False)
    else:
        # the library's own installer, the one its load() uses for a checkpoint directory: the
        # checkpoint's config names which modules are quantized, and this is what builds them
        load_model_weights(model, plan["config"], weights, path, strict=False)
    model.eval()
    tick("load_weights")
    print(memline(f" | limit {human_bytes(mx.get_memory_limit())}"
                  if ns.memory_limit_gb else ""), file=sys.stderr)
    # strict=False is what lets a checkpoint carry tensors the model has no module for (the MTP
    # block), so it cannot also be the thing that hides a name that matched nothing: every weight
    # that landed must be a parameter, and the ones that did not are reported, not dropped
    flat = dict(tree_flatten(model.parameters()))
    missed = [k for k, v in weights.items()
              if k not in flat and v.shape != (1,)]
    if missed:
        print(f"warn: {len(missed)} weights matched no module -- "
              + ", ".join(sorted(missed)[:4]), file=sys.stderr)
    print(f"loaded: {len(weights)} tensors, {n_kq} kquant modules ({n_perm} permuted), "
          f"{n_stream} streaming", file=sys.stderr)
    if store and ns.residency and store.wired:
        tick(f"residency commit ({store.wired} arenas wired)")
        print(f"residency: commit -> {store.wire()}", file=sys.stderr)

    from mlx_vlm.generate import stream_generate
    runner = Processor(tok)
    prompt = tok.apply_chat_template([{"role": "user", "content": ns.prompt}],
                                     add_generation_prompt=True, tokenize=False) \
        if tok.chat_template else ns.prompt
    print(f"template: {'yes' if tok.chat_template else 'no'}\n", file=sys.stderr)
    tick("chat template")
    # the same call mlx-vlm's input prep makes; a tokenizer's __call__ returns a single row
    # unbatched, so a bare sequence is already the row
    ids = runner(prompt).input_ids
    n_prompt = len(ids) if isinstance(ids, list) or getattr(ids, "ndim", 1) < 2 else len(ids[0])
    num_tokens = 0
    if store:
        store.phase = "prefill"        # the ledger's per-token rows split on the first token
    phase_mark, boundary = [], None
    r0 = resource.getrusage(resource.RUSAGE_SELF)      # faults during generate, bucketed below
    start, first, ids, texts = time.perf_counter(), None, [], []
    try:
        for chunk in stream_generate(model, runner, prompt, max_tokens=ns.max_tokens,
                                     temperature=ns.temp, top_p=ns.top_p, top_k=ns.top_k,
                                     min_p=ns.min_p, max_kv_size=ns.ctx_size):
            if first is None:
                first = time.perf_counter()
                tick("prefill")
                if store:
                    rb = resource.getrusage(resource.RUSAGE_SELF)
                    phase_mark.append(("prefill", n_prompt, first - start,
                                       (rb.ru_minflt - r0.ru_minflt,
                                        rb.ru_majflt - r0.ru_majflt)))
                    store.phase, boundary = "decode", rb
            ids.append(int(chunk.token))
            texts.append(chunk.text)
            num_tokens += 1
            print(chunk.text, end="", flush=True)
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
    tick("generate")
    elapsed = time.perf_counter() - start
    print(flush=True)
    if store and phase_mark:
        r_end = resource.getrusage(resource.RUSAGE_SELF)
        b = boundary or r_end
        phase_mark.append(("decode", num_tokens - 1, elapsed - (first - start),
                           (r_end.ru_minflt - b.ru_minflt, r_end.ru_majflt - b.ru_majflt)))
        store.ledger(phase_mark)
    if store:
        calls = store.hit + store.miss
        rate = 100.0 * store.hit / calls if calls else 0.0
        print(f"store: {store.hit}/{calls} hits {rate:.1f}%, {store.bytes_read / 1e6:.0f} MB read in "
              f"{store.read_s:.1f}s, {store.resolves} resolves, {ns.threads} lanes"
              f", {store.pinned} pinned/{store.pinned + store.pin_failed} tried, "
              f"{store.wired} wired/{store.wired + store.wire_failed} tried"
              + (f", ids memo {store.memo}/{store.memo + store.memo_miss} hits" if store.ids_memo
                 else ", ids memo off"),
              file=sys.stderr)
        # where the wall clock went, host side. The buckets are disjoint (a nested bucket is not
        # also charged to its parent), so leaf-book + sync + lru + reads + enqueue is the leaf path
        # and the row after the bar is what the run spent outside the leaf at all.
        b = store.t
        gen = elapsed if store.resolves else 0.0
        out = gen - sum(b.values())
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        fault_note = (f" | faults min+{r1.ru_minflt - r0.ru_minflt} "
                      f"maj+{r1.ru_majflt - r0.ru_majflt}")
        pc = store.ncalls or 1
        print(f"buckets: leaf {b['leaf']:.2f}s of {gen:.2f}s over {store.ncalls} calls "
              f"({store.nfast} no-host, {store.nfits} fits) | "
              f"sync {b['sync']:.2f} ({b['sync']/pc*1e6:.0f}us) "
              f"lru {b['lru']:.2f} ({b['lru']/pc*1e6:.0f}us) "
              f"reads {b['readwall']:.2f} ({b['readwall']/pc*1e6:.0f}us) "
              f"enqueue {b['enqueue']:.2f} ({b['enqueue']/pc*1e6:.0f}us) | elsewhere {out:.2f}"
              + (fault_note if store.resolves else ""),
              file=sys.stderr)
        if VERIFY:
            rows = sum(store.seen.values())
            bad = sum(v[2] for v in store.verified.values())
            over = sum(1 for n, s in store.seen.items() if s > VERIFY)
            print(f"verify:  {rows} rows over {len(store.verified)} leaves, {bad} byte mismatches, "
                  f"{over} leaves past the cap", file=sys.stderr)
            show = sorted(store.verified)
            ple = [n for n in show if n.endswith(ns.ple_glob)]      # the n-gram leaf, always shown
            for name in ple + [n for n in show if n not in ple][:5]:
                digest, row, bad = store.verified[name]      # not `first`: that is the timing mark
                print(f"  leaf:  {GRAY}{name} n={store.seen[name]} first_row={row} "
                      f"sha={digest.hexdigest()[:10]} bad={bad}{RESET}", file=sys.stderr)
    # prefill is the prompt through the first token, decode is everything after it -- they are
    # different costs (compute-bound vs byte-bound), so they get separate rates
    prefill_s = first - start
    decode_n, decode_s = num_tokens - 1, elapsed - prefill_s
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss      # bytes on macOS
    print(memline(f" | limit {human_bytes(mx.get_memory_limit())}"
                  if ns.memory_limit_gb else ""), file=sys.stderr)
    print(f"prefill: {n_prompt / prefill_s:.0f} tok/s | {n_prompt} tokens in "
          f"{human_seconds(prefill_s)}", file=sys.stderr)
    print(f"decode:  {decode_n / decode_s:.0f} tok/s | {decode_n} tokens in "
          f"{human_seconds(decode_s)}", file=sys.stderr)
    print(f"sha256:  {hashlib.sha256(''.join(texts).encode()).hexdigest()[:16]}",
          file=sys.stderr)
    if rss > ns.guard * 1e6:     # shouts, never kills -- the run already happened
        print(f"guard: peak RSS {human_bytes(rss)} is over the {human_bytes(ns.guard * 1e6)} "
              "ceiling", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
