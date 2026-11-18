#!/usr/bin/env python
"""Flow's proof of concept: the GGUF seam, an optional expert store, mlx-vlm.

What is Flow's lives under the leaf -- mlx-kquant's mmap loader, the codecs, the name
map, the tokenizer, the chat-template renderer -- plus the handful of conventions the
llama.cpp converter applied on the way to disk, undone. The model class, the module
tree, the ops and the generation loop are the engine's: mlx-vlm, the architecture
library, whose own ``generate`` takes the model and processor this file builds and runs
them with its own code. A checkpoint directory goes through the engine's own loader
untouched.

  *the seam*. One method-shaped hole: the engine would normally call ``mlx_vlm.load``
  on a directory of safetensors, so this file hands it the (model, tokenizer) pair it
  built from a GGUF itself and lets the engine's loop run it.

  *the store* (optional, and the only reason a larger-than-RAM MoE runs at all). One
  arena per streamed tensor -- ``kq.arena_alloc`` hands back page-aligned host memory
  wrapped no-copy in a Metal buffer, the same bytes as a writable memoryview for the
  reader and a uint8 wire-byte array for the gather kernels. A hit is a slot number. A
  miss is one ``preadv`` of that expert's byte range straight into the slot it lands in,
  then insert and evict. GGUF already stacks experts (one tensor per projection,
  ``blk.N.ffn_gate_exps.weight`` = ``[256 experts, 512, 2048]``), so one expert is a
  contiguous byte range and no repack is needed -- that is the whole gift, and it is why
  the reads are large and contiguous instead of latency-bound. Above the leaf stays the
  engine's: the router, the shared expert, the attention, the sampler, the loop. With
  no streamed tensors the model is simply resident, which is what a dense checkpoint
  gets.

The GGUF conventions the seam has to undo, all of them the converter's:

  names      blk.N.*            -> the engine's module paths
  norms      already +1'd       -> pass through; no sanitize runs
  A_log      stored -exp(A_log) -> log(-x)
  conv1d     [C,K]              -> (C,K,1), mlx's layout
  v-side     stored tiled       -> unpermute to grouped (a no-op at r == 1)
  gate rows  stored flat       -> (1, n): the shared-expert gate is a 1-output Linear
  prefix     mlx-vlm ``language_model.model.``

Sampling is the engine's own ``make_sampler`` on the CLI's parameters, so the default
(0.8 / 40 / 0.95 / 0.05) is not greedy and the ``sha256:`` row only compares against the
same command run twice. ``--temp 0`` is deterministic; against ``tools/reference-poc.py``,
whose run is greedy, it is not -- the reference does not ``model.eval()``, and the
gated-delta layers choose a different path by that flag. Streaming is a *cache*, so the
same command at two cache sizes must print the same sha: that is the correctness gate.

``mx.compile`` covers flow's own code and nothing else: the gather at the bottom of a
streamed leaf (``gather`` / ``GATHER``) -- one compile, built once at import, with the
arrays it reads passed in as arguments so every leaf shares one graph. ``--no-compile``
runs that function eager; what the engine compiles for itself (mlx-vlm's own decorated
helpers) is untouched either way, which is what makes the flag a clean A/B of our code,
and a dense run -- no streamed leaves -- reports it as n/a. Both arms must print the same
sha, and they do, exactly (max|diff| 0 on real wire bytes). The gain is per call, in us:
at the decode shape (top_k 8) iq2_s 195 -> 154, iq3_s 178 -> 166, q4_k 272 -> 169. End to
end on this box it is noise either way (13.1-13.5 compiled vs 13.4-15.1 eager at a 1 GB
budget) because a streaming run spends its decode waiting on reads: compile saves
dispatch, and a stalled pipeline has no dispatch to save.

    tools/flow-poc.py MODEL.gguf "Tell me a short story"
    tools/flow-poc.py MODEL.gguf "Tell me a short story" --temp 0 --no-compile
    tools/flow-poc.py MODEL.gguf "..." --cache-mb 1024 --max-tokens 256
    tools/flow-poc.py ~/models/Qwen3.5-0.8B-MLX-4bit "Tell me a short story"
"""

import argparse
import fcntl as fcntl_mod
import hashlib
import importlib
import os
import resource
import shutil
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import psutil
from mlx.utils import tree_flatten, tree_map_with_path

import mlx_kquant as kq
from mlx_kquant.codec_geometry import bytes_per_row
from mlx_kquant.nn import KQuantSwitchLinear, install_kquant_modules

from flow.gguf import logical_dims, pyval, tensor_offsets
from flow.tokenizer import Tokenizer


def gather(x, slots, weight, scales, bias, codec):
    """Flow's own MLX work: the whole GPU side of one streamed-leaf call -- the kquant
    gather of the slots the LRU chose, plus the bias if the leaf has one. Arrays in,
    array out, no numpy, no host round trip inside: the part compile is allowed to own.
    The LRU stays on the host (the ids have to cross to be resolved), so the call that
    reaches here already has its slots."""
    y = kq.gather_qmm(x, weight, scales, codec, rhs_indices=slots, transpose=True)
    if bias is not None:
        y = y + mx.expand_dims(bias[slots], -2)
    return y


# built once, at import -- not in a loop, and not per leaf: every leaf calls this with
# its own arrays, so one graph serves the whole model (mlx caches the compiled function,
# and the arrays are inputs, so nothing is captured as a stale constant -- verified exact
# against eager on real wire bytes at two codecs)
GATHER = mx.compile(gather)
COMPILED = True       # --no-compile points the leaves at the eager one

# llama.cpp tensor name -> the engine's module path. The architecture file owns the
# module tree; this is only its own naming, inverted. Keys are the converter's.
SUFFIX = {
    ".ffn_gate.weight": ".mlp.gate_proj.weight",
    ".ffn_up.weight": ".mlp.up_proj.weight",
    ".ffn_down.weight": ".mlp.down_proj.weight",
    ".attn_q.weight": ".self_attn.q_proj.weight",
    ".attn_k.weight": ".self_attn.k_proj.weight",
    ".attn_v.weight": ".self_attn.v_proj.weight",
    ".attn_output.weight": ".self_attn.o_proj.weight",
    ".attn_norm.weight": ".input_layernorm.weight",
    ".post_attention_norm.weight": ".post_attention_layernorm.weight",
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
    # the MoE block: the router gate, the stacked routed experts, and the shared
    # expert (resident, per the plan -- it is on every token)
    ".ffn_gate_inp.weight": ".mlp.gate.weight",
    ".ffn_gate_inp_shexp.weight": ".mlp.shared_expert_gate.weight",
    ".ffn_gate_exps.weight": ".mlp.switch_mlp.gate_proj.weight",
    ".ffn_up_exps.weight": ".mlp.switch_mlp.up_proj.weight",
    ".ffn_down_exps.weight": ".mlp.switch_mlp.down_proj.weight",
    ".ffn_gate_shexp.weight": ".mlp.shared_expert.gate_proj.weight",
    ".ffn_up_shexp.weight": ".mlp.shared_expert.up_proj.weight",
    ".ffn_down_shexp.weight": ".mlp.shared_expert.down_proj.weight",
}
PLAIN = {"token_embd.weight": "model.embed_tokens.weight",
         "output_norm.weight": "model.norm.weight",
         "output.weight": "lm_head.weight"}

# The v-side tensors the converter reorders: axis, head_dim, and the rows at the
# front that are not v-side (the qkv projection is [q | k | v], and only the V
# portion moves -- "2kd" is the [q | k] prefix width).
REORDER = {".attn_gate.weight": (0, 128, 0), ".ssm_alpha.weight": (0, 1, 0),
           ".ssm_beta.weight": (0, 1, 0), ".ssm_a": (0, 1, 0),
           ".ssm_dt.bias": (0, 1, 0), ".ssm_out.weight": (1, 128, 0),
           ".attn_qkv.weight": (0, 128, "2kd"), ".ssm_conv1d.weight": (0, 128, "2kd")}

# the engine's module holding each model class: the GGUF's architecture name is
# llama.cpp's spelling; mlx-vlm spells the same architectures with underscores
MODULE = {"qwen35": "qwen3_5", "qwen35moe": "qwen3_5_moe", "qwen4exp": "qwen4_exp"}

WIDTH, GATE = 8, 8
GRAY, RESET = "\033[90m", "\033[0m"
PROC = psutil.Process()

# macOS's real cache knobs, from <sys/fcntl.h>: they are fcntl *commands*, not open
# flags (the BSD O_NOCACHE 0x0080 that open() takes is legacy and does nothing here --
# measured). Both are per-fd, so one fd serves every lane.
F_RDAHEAD, F_NOCACHE = 45, 48



# --------------------------------------------------------------------- the config
def config_from_gguf(meta, shapes):
    """The engine's model config, from the GGUF metadata: the keys llama.cpp writes
    under its architecture namespace, plus what only the tensor shapes know (the
    vocab, and the head split of the fused v-side projections)."""
    arch = meta["general.architecture"]
    g = lambda key, default=None: pyval(meta.get(f"{arch}.{key}", default))
    head_dim = g("attention.key_length")
    sections = [int(x) for x in (g("rope.dimension_sections") or [])][:3]
    rot = g("rope.dimension_count") or head_dim

    cfg = {
        "model_type": arch,
        "hidden_size": g("embedding_length"),
        "intermediate_size": g("feed_forward_length"),
        "num_hidden_layers": g("block_count"),
        "num_attention_heads": g("attention.head_count"),
        "num_key_value_heads": g("attention.head_count_kv"),
        "head_dim": head_dim,
        "rms_norm_eps": g("attention.layer_norm_rms_epsilon"),
        "vocab_size": logical_dims(shapes, "token_embd.weight")[0],
        "max_position_embeddings": g("context_length"),
        "tie_word_embeddings": "output.weight" not in shapes,
        "attention_bias": bool(g("attention.bias", False)),
        "eos_token_id": pyval(meta.get("tokenizer.ggml.eos_token_id")),
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": g("rope.freq_base", g("rope.theta", 10000.0)),
            "partial_rotary_factor": rot / head_dim,
            "mrope_section": sections or [11, 11, 10],
        },
    }

    # the gated-delta block, when the checkpoint has one: head counts and dims fall
    # out of the metadata and the fused projections' shapes
    if (inner := g("ssm.inner_size")) is not None:
        state = pyval(g("ssm.state_size"))
        cfg["linear_value_head_dim"] = state
        cfg["linear_num_value_heads"] = inner // state
        cfg["linear_num_key_heads"] = g("ssm.group_count")
        cfg["linear_conv_kernel_dim"] = g("ssm.conv_kernel")
        if "blk.0.attn_qkv.weight" in shapes:
            qkv = logical_dims(shapes, "blk.0.attn_qkv.weight")[0]
            kdim = (qkv - inner) // 2
            cfg["linear_key_head_dim"] = kdim // cfg["linear_num_key_heads"]
    if (experts := g("expert_count")) is not None:
        cfg["num_experts"] = int(pyval(experts))
        cfg["num_experts_per_tok"] = int(pyval(g("expert_used_count")))
        cfg["moe_intermediate_size"] = int(pyval(g("expert_feed_forward_length")))
        cfg["shared_expert_intermediate_size"] = int(
            pyval(g("expert_shared_feed_forward_length")))
    if (interval := g("full_attention_interval")) is not None:
        cfg["full_attention_interval"] = interval
    # a checkpoint can carry a multi-token-prediction block as its last block; the
    # engine's text model does not build it, so it is reported and left on disk
    n = g("block_count")
    if f"blk.{n - 1}.nextn.eh_proj.weight" in shapes:
        cfg["num_hidden_layers"] = n - 1
        cfg["mtp_block"] = n - 1
    return cfg


def arch_module(cfg):
    """The engine's module holding the model class, spelled mlx-vlm's way."""
    return MODULE.get(cfg["model_type"].replace("_", ""), cfg["model_type"])


# ------------------------------------------------------------------- the GGUF seam
class GGUFTokenizer:
    """``flow.tokenizer`` behind the interface the engine wants: ``get_vocab``,
    ``apply_chat_template``, ``encode``/``decode``, ``pad_token``/``eos_token``, and
    the HF-style ``__call__`` mlx-vlm's text-only input prep uses. The vocab is what
    the GGUF carries; the template is the GGUF's own, rendered by flow's renderer."""

    def __init__(self, fields):
        self.tok = Tokenizer(fields)
        self.fields = fields
        self.chat_template = fields.get("tokenizer.chat_template")
        self.eos_token_id = pyval(fields.get("tokenizer.ggml.eos_token_id"))
        self.bos_token_id = pyval(fields.get("tokenizer.ggml.bos_token_id"))
        self.pad_token = None
        self.pad_token_id = self.eos_token_id
        self.eos_token = None
        self.bos_token = None
        self.all_special_ids = []
        self.tokenizer = self

    def get_vocab(self):
        return {t: i for i, t in enumerate(self.fields["tokenizer.ggml.tokens"])}

    def encode(self, text, add_special_tokens=True):
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids):
        return self.tok.decode(list(ids))

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True,
                            tokenize=True, **kwargs):
        out = self.tok.render(messages, tools=tools,
                              add_generation_prompt=add_generation_prompt, **kwargs)
        return self.encode(out, add_special_tokens=False) if tokenize else out

    def __call__(self, prompts, add_special_tokens=True, padding=True,
                 padding_side="left", return_tensors="mlx", **kwargs):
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


def unpermute(t, k, r, head_dim, axis):
    """Tiled order -> grouped order, the converter's reorder inverted. Whole head
    blocks move together, so on wire bytes it is a permutation of self-contained
    rows and stays lazy; the one axis where it cannot (the packed axis of a quantized
    tensor, which is ``ssm_out``) has to run on dequantized bytes instead."""
    blocks = [j * k + g for g in range(k) for j in range(r)]
    idx = mx.array([b * head_dim + d for b in blocks for d in range(head_dim)],
                   dtype=mx.int32)
    return mx.take(t, idx, axis=axis)


def path_for(name, prefix=""):
    """The engine's module path a GGUF name maps to, or ``None`` when the name map
    does not cover it. ``prefix`` is the engine's own root: mlx-vlm's text stack hangs
    off ``language_model.``, and a checkpoint directory has no prefix at all."""
    key = "." + name.split(".", 2)[2] if name.startswith("blk.") else "." + name
    if key not in SUFFIX and name not in PLAIN:
        return None
    base = PLAIN[name] if name in PLAIN else \
        f"model.layers.{name.split('.')[1]}" + SUFFIX[key]
    return prefix + base


def weights_from_gguf(arrays, codecs, shapes, cfg, prefix="", skip_block=None):
    """(path, array) pairs, the per-tensor codec map the install seam keys on, and the
    paths that stopped being mmap views. Nothing is dequantized and nothing stored is
    copied -- the arrays are mmap views and the rewrites are graph nodes on them. The
    one exception is a reorder along the packed axis: it cannot be done on wire bytes,
    so it dequantizes, costs a copy, and leaves the leaf stock rather than kquant."""
    k = cfg.get("linear_num_key_heads")
    r = (cfg.get("linear_num_value_heads") or 0) // k if k else 1
    kd = cfg.get("linear_key_head_dim")

    per_tensor, weights, stored = {}, [], []
    for name in shapes:
        if name not in arrays:
            continue                                        # streamed: the store's, not ours
        if name.startswith("blk.") and skip_block is not None \
                and int(name.split(".")[1]) == skip_block:
            continue                                        # the MTP block
        key = "." + name.split(".", 2)[2] if name.startswith("blk.") else "." + name
        path = path_for(name, prefix)
        if path is None:
            continue                                        # not in the name map

        quantized = name in codecs
        scales = arrays[f"{name.rsplit('.', 1)[0]}.scales"] if quantized else None
        data, was_stored = arrays[name], False

        if r > 1 and key in REORDER:
            axis, hd, front = REORDER[key]
            front = 2 * kd * k if front == "2kd" else front
            idx = mx.array([b * hd + d for b in
                            [j * k + g for g in range(k) for j in range(r)]
                            for d in range(hd)], dtype=mx.int32)
            if axis != 0:
                # along the packed axis it cannot be a wire permutation: the rows are
                # quant blocks, so this one runs on dequantized bytes, is a real copy,
                # and has to load onto the stock module -- a kquant leaf wants wire bytes
                data = unpermute(kq.dequantize(data, scales, codecs[name],
                                               dtype=mx.float32), k, r, hd, axis)
                quantized, was_stored = False, True
            else:
                # along the logical-out axis every row is a self-contained block, so
                # the reorder is a permutation of wire bytes and stays a lazy view
                moved = mx.take(data[front:], idx, axis=0)
                data = mx.concatenate([data[:front], moved], axis=0) if front else moved
        if key == ".ssm_a" and not quantized:     # stored -exp(A_log)
            data = mx.log(-data)                  # a graph node on the view, not a copy
        if key == ".ssm_conv1d.weight" and not quantized and data.ndim == 2:
            data = data.reshape(*data.shape, 1)   # mlx's conv layout (a view)
        if key == ".ffn_gate_inp_shexp.weight" and data.ndim == 1:
            data = data.reshape(1, *data.shape)   # a 1-output Linear, stored flat (a view)
        if was_stored:
            stored.append(path)

        if quantized:
            per_tensor[path] = codecs[name]
            weights.append((path, data))
            weights.append((path.rsplit(".", 1)[0] + ".scales", scales))
        else:
            weights.append((path, data))
    return weights, per_tensor, stored


# ------------------------------------------------------------------- the expert store
class ExpertStore:
    """A byte-budgeted LRU of routed experts, read straight off the GGUF.

    ``tensors`` maps each streamed tensor to ``(codec, logical_dims, bytes_per_expert)``;
    the arena it gets is ``(slots, out, bytes_per_row)``, which is why the per-expert
    range and the arena slot have to agree (asserted). Slots come from the budget split
    evenly across the tensors and capped at each tensor's table (``allocate``), so a
    bigger budget means more residency, not bigger arenas, and a budget past the corpus
    allocates the corpus.

    The arena is what the kernels reference, so the resident set *is* the arena and the
    engine's expert ids come back remapped to slots. The budget is the whole game: the
    reads are large and contiguous, and per-layer host resolution costs a sync -- which
    is why the leaf skips the host entirely when the arena is the whole table.
    """

    def __init__(self, path, tensors, budget, top_k, slots=0, min_slots=16,
                 nocache=False, lanes=4, layer_resolve=True):
        self.tensors = tensors
        self.fd = os.open(str(path), os.O_RDONLY)
        self.ranges = tensor_offsets(path)
        self.nocache = nocache
        if nocache:
            # the arena is the cache, so the file bytes do not need a second home; and
            # the access is random, so the kernel's sequential guess is wrong. Measured
            # on the 35B's expert ranges: +45% and +33% at one lane, and they stop
            # mattering once the reads run several lanes deep.
            fcntl_mod.fcntl(self.fd, F_NOCACHE, 1)
            fcntl_mod.fcntl(self.fd, F_RDAHEAD, 0)
        self.lanes = max(1, int(lanes))
        self.pool = ThreadPoolExecutor(max_workers=self.lanes) if self.lanes > 1 else None
        # a layer's three projections route the same experts, so one resolve can fill all
        # three arenas and read every miss in one batch (see slots_for); the flag is the
        # A/B -- off, each projection resolves and reads for itself
        self.layer_resolve = bool(layer_resolve)
        self.group = {n: [n] + [m for m in tensors if m.split(".")[1] == n.split(".")[1]
                                and m != n] for n in tensors}
        # an arena has to hold more than one call's routed set, or there is nothing to
        # evict that the current call is not about to use
        self.min_slots = max(int(min_slots), 2 * top_k)
        self.slots = self.allocate(budget, slots)
        self.arenas = {}
        self.hot, self.free = {}, {}
        self.hit = self.miss = self.bytes_read = 0
        self.read_s = self.resolves = 0
        for name, (codec, dims, per) in tensors.items():
            n = self.slots[name]
            shape = [n, dims[1], bytes_per_row(codec, dims[2])]
            assert n * shape[1] * shape[2] == n * per, name
            arr, view = kq.arena_alloc(shape, 1)
            self.arenas[name] = (arr, view)
            self.hot[name], self.free[name] = OrderedDict(), list(range(n))
            if n >= dims[0]:
                # an arena the size of the whole table is filled once, at build, and
                # the leaf's no-host fast path is then the honest path: it reads the
                # arena, and the arena has the file in it. One preadv per tensor.
                fd = os.open(str(path), os.O_RDONLY)
                got = os.preadv(fd, [view[:dims[0] * per]], self.ranges[name][0])
                os.close(fd)
                assert got == dims[0] * per, (name, got)
                self.bytes_read += got
                self.hot[name] = OrderedDict((e, e) for e in range(dims[0]))
                self.free[name] = list(range(dims[0], n))

    def allocate(self, budget, slots=0):
        """Arena slots per tensor: an even byte split, capped at the tensor's own table
        -- a tensor cannot hold more resident experts than it has experts, so an arena
        bigger than the table is memory the cache cannot use, and a budget past the size
        of the whole expert corpus should cost the corpus, not the budget. The bytes the
        caps free go back to the tensors that can still use them, so a budget the size
        of the corpus fills every arena exactly (the ceiling the budget cannot beat).
        ``--slots`` pins the count, still capped at the table.
        """
        room = {n: d[0] for n, (_, d, _) in self.tensors.items()}
        if slots:
            return {n: min(r, int(slots)) for n, r in room.items()}
        live, left, out = set(self.tensors), float(budget), {}
        while live:
            share = left / len(live)
            capped = [n for n in live if share >= room[n] * self.tensors[n][2]]
            if not capped:
                for n in live:
                    out[n] = max(self.min_slots, int(share // self.tensors[n][2]))
                break
            for n in capped:
                left -= room[n] * self.tensors[n][2]
                out[n] = room[n]
                live.discard(n)
        return out

    def wire(self, name):
        """The arena array the gather kernels read, and its writable twin."""
        return self.arenas[name]

    def slots_for(self, name, ids):
        """Expert ids -> arena slots, in the order asked. Whole-call, so eviction can
        skip what this call is about to use, and distinct, because a call routes to the
        same hot expert from several rows all the time -- resolving it once is the
        difference between one read and fifteen.

        A layer's three projections route the same experts (measured: identical id lists
        92.5% of the time), so one resolve fills all three arenas and reads every miss in
        one batch -- the queue depth the lanes want, 10.7 jobs per batch instead of 3.4,
        measured +31% at 2 GB and +32% at 1 GB. The call that pays for it is the one that
        was going to wait anyway; the other two find their arena warm and read nothing.
        Off (--no-layer-resolve), each projection resolves and reads for itself.
        """
        self.resolves += 1
        want = list(dict.fromkeys(int(e) for e in ids))
        group = self.group[name] if self.layer_resolve else [name]
        if len(want) > min(self.slots[n] for n in group):
            # a set sized for this arena (an in_fits fit is) can overflow a sibling's
            # smaller one, so batch only what every arena in the group can hold
            group = [name]
        jobs = []
        for n in group:
            jobs += self.reserve(n, want)
        self.read_many(jobs)        # the call's misses, several lanes deep
        hot = self.hot[name]
        return [hot[int(e)] for e in ids]

    def reserve(self, name, want):
        """One tensor's LRU pass over a call's distinct experts: the hits move to the
        end of the LRU, the misses get a slot and come back as read jobs."""
        hot, free = self.hot[name], self.free[name]
        jobs = []
        assert len(want) <= len(hot) + len(free), \
            f"{name}: {len(want)} distinct experts in a {len(hot) + len(free)}-slot arena"
        for e in want:
            if e in hot:
                hot.move_to_end(e)                      # the Zipf head should stay put
                self.hit += 1
                continue
            if free:
                slot = free.pop(0)
            else:
                victim = next((k for k in hot if k not in want), None)
                assert victim is not None, \
                    f"{name}: nothing to evict that this call wants"
                slot = hot.pop(victim)                  # the victim's slot is the room
            jobs.append((name, e, slot))
            hot[e] = slot                               # insert at the LRU's end
            self.miss += 1
        return jobs

    def read_many(self, jobs):
        """A call's misses, read concurrently. Lanes are the only queue depth there is
        (macOS has no io_uring; pread releases the GIL, so threads are the lanes) -- and
        they are the biggest lever on this path: 1.3 GB/s at one lane, 4.8 at four, 4.2
        at eight. The reads still have to *finish* before the leaf enqueues its kernel,
        so the pool is joined here, inside the call, on the host round-trip the leaf
        already pays for."""
        if not jobs:
            return
        if self.pool is None or len(jobs) == 1:
            for job in jobs:
                self.read(*job)
            return
        list(self.pool.map(lambda job: self.read(*job), jobs))

    def read(self, name, expert, slot):
        """One expert's byte range, off the file, into the slot that holds it. The
        memoryview is the whole allocation seen as bytes -- the array is the same
        memory seen as the arena -- so the slot is a byte slice, not an index."""
        _, view = self.arenas[name]
        off, nbytes = self.ranges[name]
        per = self.tensors[name][2]
        start = time.perf_counter()
        got = os.preadv(self.fd, [view[slot * per:(slot + 1) * per]], off + expert * per)
        self.read_s += time.perf_counter() - start
        self.bytes_read += got
        assert got == per, (name, expert, got, per)

    def wire_residency(self):
        """Ask Metal to keep the arenas wired (``MTLResidencySet``, macOS 15+). The
        arenas are what an over-RAM run cannot afford to have paged."""
        for name in self.tensors:
            kq.residency_insert(self.arenas[name][0])
        return kq.residency_commit()


class StreamingSwitch(KQuantSwitchLinear):
    """mlx-kquant's switch leaf with the file replaced by an arena.

    The call contract is the engine's (mlx-vlm's ``SwitchGLU`` hands the leaf ``x`` and
    its per-row expert ids, sorted when it has enough rows to have sorted them): rows of
    ``x`` correspond one-to-one with rows of ``indices``, so resolving the ids to slots
    and keeping everything in the same order is the whole job. The ids have to reach the
    host to be resolved, and that is a sync -- the per-layer tax the design measures at
    ~1-10 ms/token. When the arena *is* the whole table nothing needs the host and the
    leaf is mlx-kquant's again.
    """

    def __init__(self, n_experts, out_dims, in_dims, bias, codec, store, name):
        super().__init__(n_experts, out_dims, in_dims, bias, codec)
        self.store, self.tname, self.table = store, name, n_experts
        self.weight, self.view = store.wire(name)
        self.arena = self.weight.shape[0]               # slots
        self.gather_fn = GATHER if COMPILED else gather     # flow's own, once

    def _gather(self, x, slots):
        """The per-row gather, through whichever version of flow's function is armed."""
        return self.gather_fn(x, slots, self.weight, self.scales,
                              self.get("bias"), self.kquant_type)

    def __call__(self, x, indices, sorted_indices=False, x_rows=None):
        if self.table <= self.arena:            # the arena is the whole table: no host
            return super().__call__(x, indices, sorted_indices, x_rows)
        ids = np.array(indices).reshape(-1)           # the sync; the LRU needs them
        if len(set(int(e) for e in ids)) > self.arena:
            return self.in_fits(x, indices, x_rows)   # more experts than the arena
        # one slot per pair, in the pairs' own order -- slots_for resolves a repeated
        # expert once and hands the per-pair list back in the order it was asked
        slots = mx.array(np.asarray(self.store.slots_for(self.tname,
                                                         [int(e) for e in ids]),
                                    dtype=np.uint32).reshape(np.array(indices).shape))
        # the slots are in the incoming rows' order, which is not sorted -- so the
        # plain per-row gather path is the honest one, at prefill sizes as at decode
        if x_rows is not None:      # the engine's own x_rows contract, and pure MLX
            x = mx.take(x.reshape(-1, x.shape[-1]), x_rows.reshape(-1), axis=0)[:, None, :]
        return self._gather(x, slots)

    def in_fits(self, x, indices, x_rows):
        """The call routes to more experts than the arena holds -- an unchunked prefill
        does -- so run it in fits: gather at most an arena's worth of experts at a time,
        reading each one as its group comes up. The bytes read are the same; only the
        batching changes, and the rows stay in the order the call asked for."""
        ids = np.array(indices).reshape(-1)
        shape = np.array(indices).shape
        xflat = x.reshape(-1, x.shape[-1])
        if x_rows is not None:
            xflat = mx.take(xflat, mx.array(np.array(x_rows).reshape(-1)), axis=0)
        # which activation row each pair uses: one per pair when the call handed us
        # sorted rows, one per token broadcast over its experts otherwise
        paired = xflat.shape[0] == ids.size
        pair_row = (np.arange(ids.size) if paired else
                    np.repeat(np.arange(xflat.shape[0]), ids.size // xflat.shape[0]))
        fits, seen, cur = [], [], []
        for p, e in enumerate(ids):
            if e not in seen:
                if len(seen) == self.arena:               # this fit is full: start one
                    fits.append((seen, cur))
                    seen, cur = [], []
                seen.append(int(e))
            cur.append(p)                                # the pairs this fit answers
        if cur:
            fits.append((seen, cur))
        out = []
        for experts, pairs in fits:
            slots = dict(zip(experts, self.store.slots_for(self.tname, experts)))
            fit = self._gather(
                mx.take(xflat, mx.array(pair_row[np.array(pairs)]), axis=0)[:, None, :],
                mx.array(np.asarray([slots[int(ids[p])] for p in pairs], dtype=np.uint32)))
            # the next fit's reads overwrite the arena, so this fit's rows have to be
            # off the buffer before they happen -- mlx would otherwise run every fit
            # against the last fit's bytes. The ids sync does this for a single fit;
            # inside one call there is nothing else to order the fits.
            mx.eval(fit)
            out.append(fit)
        y = out[0] if len(out) == 1 else mx.concatenate(out)
        # the rows go back in the order the call listed them, in the shape its own
        # gather would have answered with: one per pair, or one per token per expert
        return y.reshape((ids.size, 1, y.shape[-1]) if paired
                         else tuple(shape) + (y.shape[-1],))


def install_streaming(model, store, by_path):
    """Swap the streamed leaves for arena-backed ones. mlx-kquant's installer type-tests
    mlx-lm's switch classes and will not recognize mlx-vlm's, so this pass keys on the
    module path instead."""
    def replace(path, module):
        if f"{path}.weight" not in by_path:
            return module
        name, codec, dims = by_path[f"{path}.weight"]
        return StreamingSwitch(dims[0], dims[1], dims[2], "bias" in module, codec,
                               store, name)

    leaves = tree_map_with_path(replace, model.leaf_modules(),
                                is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return sum(1 for _, m in tree_flatten(leaves) if isinstance(m, StreamingSwitch))


# ---------------------------------------------------------------------------- the build
def build(path, template, ns):
    """GGUF in, (model, tokenizer, report) out. The model class is the engine's, the
    dense weights are mmap views, the routed experts are arenas, and the tokenizer is
    flow's. Everything above the leaves is the engine's too."""
    table = tensor_offsets(path)                        # the tensor table, header only
    streamed = {} if ns.no_stream else {
        n: info for n, info in table.items() if n.endswith(ns.stream_glob)}
    arrays, codecs, meta, shapes = kq.load_gguf(str(path), skip=list(streamed))
    cfg = config_from_gguf(meta, shapes)

    arch = importlib.import_module(f"mlx_vlm.models.{arch_module(cfg)}")
    config = arch.ModelConfig.from_dict({
        "model_type": cfg["model_type"], "text_config": arch.TextConfig.from_dict(cfg),
        "vision_config": arch.VisionConfig.from_dict({})})
    model = arch.Model(config)                          # the vision tower stays lazy
    prefix, strict = "language_model.", False

    store = None
    if streamed:
        store = ExpertStore(path, {n: (codecs[n], logical_dims(shapes, n),
                                       info[1] // logical_dims(shapes, n)[0])
                                   for n, info in streamed.items()},
                            ns.cache_mb * 1_000_000, int(pyval(cfg["num_experts_per_tok"])),
                            ns.slots, ns.min_slots, ns.nocache, ns.lanes,
                            ns.layer_resolve)
        if ns.wire and not store.wire_residency():
            print("warn: the residency set is unavailable (macOS 15+)", file=sys.stderr)

    # the resident set through mlx-kquant's installer; the streamed set through the
    # path-keyed pass above. weights_from_gguf never sees the streamed tensors: the
    # loader hands back shapes and codecs for skipped names, not arrays.
    weights, per_tensor, stored = weights_from_gguf(
        arrays, codecs, shapes, cfg, prefix, cfg.get("mtp_block"))
    n_kq = install_kquant_modules(model, per_tensor)
    n_stream = install_streaming(model, store, {
        path_for(n, prefix): (n, codecs[n], logical_dims(shapes, n))
        for n in streamed}) if store else 0
    model.load_weights(weights, strict=strict)          # does not eval: views stay views
    model.eval()                                        # production convention

    # what landed where: every loaded path has to be a parameter, and the parameters
    # that were not loaded are exactly the arenas (the streamed leaves carry theirs)
    flat = dict(tree_flatten(model.parameters()))
    loaded = {k for k, _ in weights}
    assert not (loaded - set(flat)), sorted(loaded - set(flat))[:4]

    tok = GGUFTokenizer(meta)
    if template != "auto":
        tok.chat_template = None if template == "off" else Path(template).read_text()
    # mlx-vlm's generate drives a processor that carries its own stopping criteria --
    # the engine's class, built on the vocab the GGUF ships
    from mlx_vlm.tokenizer_utils import TokenizerWrapper
    from mlx_vlm.utils import StoppingCriteria

    if tok.eos_token_id is not None:
        tok.stopping_criteria = StoppingCriteria([tok.eos_token_id], tokenizer=tok)
    return model, TokenizerWrapper(tok), {
        "native": False, "modules": n_kq + n_stream, "tensors": len(weights),
        "stored": stored, "arch": cfg["model_type"],
        "mtp": cfg.get("mtp_block") is not None, "r": (
            cfg.get("linear_num_value_heads") or 0) // (cfg.get("linear_num_key_heads") or 1),
        "streamed": len(streamed), "store": store,
        "resident": sum(i[1] for n, i in table.items() if n not in streamed),
        "params": len(flat), "loaded": len(loaded), "unmatched": sorted(loaded - set(flat))[:4]}


def build_native(path):
    """No seam: the engine's own loader, on its own checkpoint directory."""
    from mlx_vlm import load

    model, tok = load(path)
    return model, tok, {"native": True, "modules": 0, "tensors": 0, "stored": [],
                        "arch": "checkpoint", "mtp": False, "r": 0, "streamed": 0,
                        "store": None, "resident": checkpoint_size(path), "params": 0,
                        "loaded": 0, "unmatched": []}


# ----------------------------------------------------------------------- the engine
class Engine:
    """mlx-vlm's own generate, on the model and processor this file hands it."""

    def __init__(self, model, tokenizer):
        self.model, self.processor = model, tokenizer

    def generate(self, prompt, ns, unlimited=10**9):
        from mlx_vlm.generate import stream_generate

        return stream_generate(self.model, self.processor, prompt,
                               max_tokens=ns.max_tokens or unlimited,
                               temperature=ns.temp, top_p=ns.top_p, top_k=ns.top_k,
                               min_p=ns.min_p, max_kv_size=ns.ctx_size)


def run(runner, tok, prompt, ns):
    """Stream one prompt to stdout, one chunk per token, through the engine. A
    Ctrl-C ends the run where it stands and the numbers survive it."""
    start, first, stopped = now(), None, False
    ids, texts = [], []
    counted = None
    try:
        for chunk in runner.generate(prompt, ns):
            first = first or now()
            if getattr(chunk, "prompt_tokens", 0):
                counted = chunk.prompt_tokens      # the engine's own count
            token = chunk.token if isinstance(chunk.token, int) else int(chunk.token)
            ids.append(token)
            texts.append(chunk.text)
            print(chunk.text, end="", flush=True)
            if (rss := PROC.memory_info().rss) > ns.guard * 1e6:
                print(f"warn: rss {human_bytes(rss)} over the {ns.guard} MB guard "
                      f"at token {len(ids)}", file=sys.stderr)
    except KeyboardInterrupt:
        stopped = True
    end = now()
    print(flush=True)
    if counted is None:
        counted = len(tok.encode(prompt)) if hasattr(tok, "encode") else 0
    n_prompt = counted
    ttft = (first or end) - start
    return {"stopped": stopped, "tokens": len(ids), "prompt_tokens": n_prompt,
            "ids": ids, "texts": texts, "ttft_s": ttft, "wall_s": end - start,
            "prefill_s": ttft, "decode_s": end - (first or end)}


# ------------------------------------------------------------------------ the report
def now():
    """Monotonic clock reference for the harness timings."""
    return time.perf_counter()


def mem():
    """``(peak_rss, current_rss)`` in bytes -- resource's high-water mark, psutil's now."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), PROC.memory_info().rss


def chain(ids, max_period=64):
    """The project's degeneration gate: longest constant-period run, >= 8 is a loop."""
    best = (1, 0)
    for p in range(1, min(max_period, max(1, len(ids) // 3)) + 1):
        run_ = 0
        for i in range(len(ids) - p):
            if ids[i] == ids[p + i]:
                run_ += 1
                best = max(best, (run_ + 1, p))
            else:
                run_ = 0
    return best


def gray(text):
    return f"{GRAY}{text}{RESET}" if sys.stderr.isatty() else text


def human_bytes(n):
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if unit == "B" and n < 1000:
            return f"{int(n)} B"
        if n < 1000:
            return f"{n:.2f} {unit}" if n < 10 else f"{n:.1f} {unit}"
        n /= 1000.0
    return f"{n:.1f} PB"


def human_seconds(s):
    if s < 1:
        return f"{s:.2f}s"
    if s < 60:
        return f"{s:.1f}s"
    m, s = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def checkpoint_size(path):
    """What the checkpoint costs on disk -- the file it is, or a directory's shards."""
    if path.is_file():
        return path.stat().st_size
    shards = list(path.glob("*.safetensors")) + list(path.glob("*.bin"))
    return sum(p.stat().st_size for p in shards)


def streamed_bytes(store):
    """What the arenas hold, in bytes -- the residency the budget bought."""
    return sum(t[2] * (len(store.hot[n]) + len(store.free[n]))
               for n, t in store.tensors.items()) if store else 0


def slots_line(store):
    """The arena sizes, which the budget derived unless --slots pinned them."""
    return "/".join(str(s) for s in sorted(
        {len(store.hot[n]) + len(store.free[n]) for n in store.tensors})) if store else "-"


def metrics(size, load_s, run_, loader, ns):
    """The run's numbers, on stderr, so stdout stays the answer alone."""
    c, p = chain(run_["ids"])
    sampler = ("greedy" if ns.temp == 0 else
               f"temp {ns.temp} top_k {ns.top_k} top_p {ns.top_p} min_p {ns.min_p}")
    seed = "random" if ns.seed is None else ns.seed
    rate = (run_["tokens"] - 1) / run_["decode_s"] if run_["decode_s"] and run_["tokens"] > 1 else 0.0
    store = loader["store"]
    rows = [("load:", f"{human_bytes(size)} in {human_seconds(load_s)}"),
            ("resident:", f"{human_bytes(loader['resident'])} in {loader['loaded']}"
                          f" tensors, {loader['modules'] - loader['streamed']} kquant modules"),
            ("streamed:", f"{human_bytes(streamed_bytes(store))} in {loader['streamed']}"
                          f" arenas at {slots_line(store)} slots, LRU"
                          f"{'/layer' if store.layer_resolve else '/projection'}, reads "
                          f"{'F_NOCACHE' if store.nocache else 'page cache'}"
                          f"{', wired' if ns.wire else ''}" if store else
                          "nothing -- everything resident, no store")]
    if store:
        calls = store.hit + store.miss
        rows.append(("store:", f"{store.hit}/{calls} hits "
                               f"({100 * store.hit / calls if calls else 0:.0f}%), "
                               f"{human_bytes(store.bytes_read)} read in "
                               f"{human_seconds(store.read_s)}"
                               + (f" [{100 * store.read_s / run_['decode_s']:.0f}% of decode]"
                                  if run_["decode_s"] else "")
                               + f", {store.resolves} resolves"))
    rows += [
        ("prefill:", f"{run_['prompt_tokens'] / run_['prefill_s'] if run_['prefill_s'] else 0:.1f}"
                     f" tok/s, {run_['prompt_tokens']} tokens "
                     f"in {human_seconds(run_['prefill_s'])}"),
        ("decode:", f"{'>= ' if ns.temp else ''}{rate:.1f} tok/s, {run_['tokens']} tokens "
                    f"in {human_seconds(run_['decode_s'])}"),
        ("peak:", f"{human_bytes(mx.get_peak_memory())} MLX, {human_bytes(mem()[0])} RSS"),
        ("engine:", f"mlx-vlm{' native loader' if loader['native'] else ' gguf seam'} "
                    f"arch {loader['arch']} compile "
                    f"{'on' if COMPILED else 'off'}{'' if loader['streamed'] else ' n/a'} "
                    f"sampler {sampler} seed {seed} ctx {ns.ctx_size}"),
        ("loader:", f"kquant modules {loader['modules']} tensors {loader['tensors']} "
                    f"(r={loader['r']}{' mtp skipped' if loader['mtp'] else ''})"),
        ("stored:", f"{len(loader['stored'])} copies"
                    + ("" if not loader["stored"] else " -- " + ", ".join(loader["stored"][:4]))),
        ("chain:", f"{c} period {p} -> {'LOOPS' if c >= GATE else 'COHERENT'} "
                   f"(gate >= {GATE})"),
        ("sha256:", hashlib.sha256("".join(run_["texts"]).encode()).hexdigest()[:16])]
    if loader["unmatched"]:
        rows.append(("unmatched:", ", ".join(loader["unmatched"])))
    if run_["stopped"]:
        rows.append(("stopped:", f"ctrl-c after {run_['tokens']} tokens"))
    print(gray("-" * shutil.get_terminal_size((80, 24)).columns), file=sys.stderr)
    for label, value in rows:
        print(gray(f"{label:<{WIDTH}} {value}"), file=sys.stderr)


# ---------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools/flow-poc.py")
    ap.add_argument("model", help="the GGUF, or a checkpoint directory")
    ap.add_argument("prompt", help="the prompt, or the user message")
    ap.add_argument("-c", "--ctx-size", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=None, help="default unlimited")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("-s", "--seed", type=int, default=None, help="default random")
    ap.add_argument("--chat-template", default="auto",
                    help="auto (from the model), off (raw prompt), or a template path")
    ap.add_argument("--guard", type=int, default=6_000,
                    help="RSS ceiling in MB; shouts on stderr, never kills")
    ap.add_argument("--no-compile", dest="compile", action="store_false", default=True,
                    help="run flow's own gather eager instead of compiled (the A/B). "
                         "Compile covers flow's code only -- the leaf's gather; what the "
                         "engine compiles for itself stays compiled either way")
    ap.add_argument("--cache-mb", type=int, default=1024,
                    help="byte budget for the expert arenas, split across the tensors")
    ap.add_argument("--slots", type=int, default=0,
                    help="arena slots per streamed tensor (default: from the budget)")
    ap.add_argument("--min-slots", type=int, default=16,
                    help="arena floor when the budget runs out; two top-k at least")
    ap.add_argument("--stream-glob", default="_exps.weight",
                    help="which GGUF tensor names stream (default: the routed experts)")
    ap.add_argument("--no-stream", action="store_true",
                    help="load everything resident -- no store, no host sync")
    ap.add_argument("--lanes", type=int, default=8,
                    help="concurrent readers (threads are the only queue depth here); "
                         "measured 1.3 GB/s at 1 lane, 4.8 at 4, 4.2 at 8 -- cold, that "
                         "is: warm, lanes 1/4/8/16 are within noise at a 1 GB budget")
    ap.add_argument("--no-layer-resolve", dest="layer_resolve", action="store_false",
                    default=True,
                    help="resolve each projection on its own (the shipped shape) instead "
                         "of resolving a layer once and reading all three projections' "
                         "misses in one batch; the A/B, worth +31 pct at 2 GB and +32 pct "
                         "at 1 GB")
    ap.add_argument("--nocache", action="store_true",
                    help="read misses through fcntl F_NOCACHE (48) + no readahead: the "
                         "arena is the cache, not the page cache")
    ap.add_argument("--wire", action="store_true",
                    help="put the arenas in Metal's residency set (macOS 15+)")
    ns = ap.parse_args(list(argv) if argv is not None else None)

    global COMPILED
    if not ns.compile:
        COMPILED = False              # the leaves run flow's gather eager; the engine's
                                      # own compiled functions are not touched

    if ns.seed is not None:
        mx.random.seed(ns.seed)

    path = Path(ns.model).expanduser()
    t0 = now()
    if path.is_dir():
        model, tok, loader = build_native(path)
    else:
        model, tok, loader = build(path, ns.chat_template, ns)
    load_s = now() - t0
    ns.rss_after_load = mem()[1]

    runner = Engine(model, tok)
    source = "template" if tok.chat_template else "raw"
    stream = (f"{loader['streamed']} arenas, {ns.cache_mb} MB budget"
              if loader["store"] else "off (everything resident)")
    print(f"model:   {path}\nengine:  mlx-vlm ({'native loader' if loader['native'] else 'gguf seam'})"
          f"\nstream:  {stream}\ncompile: {'on' if COMPILED else 'off'}"
          f"{'' if loader['streamed'] else ' (n/a: nothing of ours to compile)'}"
          f"\ntemplate: {ns.chat_template} -> {source}\nsampler: "
          f"{'greedy' if ns.temp == 0 else f'temp {ns.temp}'}   seed: "
          f"{'random' if ns.seed is None else ns.seed}\n", file=sys.stderr)
    prompt = (tok.apply_chat_template([{"role": "user", "content": ns.prompt}],
                                      add_generation_prompt=True, tokenize=False)
              if source == "template" else ns.prompt)

    run_ = run(runner, tok, prompt, ns)
    metrics(checkpoint_size(path), load_s, run_, loader, ns)
    return 130 if run_["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
