#!/usr/bin/env python
"""Flow's expert streaming POC: the GGUF seam, plus a byte-budgeted expert store.

Everything Flow owns lives under the leaf -- mlx-kquant's mmap loader, the codecs,
the name map, the tokenizer -- and the engine owns the model class, the module tree,
the ops and the generation loop (``tools/flow-poc.py`` is that seam on its own, with
no streaming). What this file adds is the one piece a larger-than-RAM MoE needs:

  *the store*. One arena per streamed tensor -- ``kq.arena_alloc`` hands back
  page-aligned host memory wrapped no-copy in a Metal buffer, the same bytes as a
  writable memoryview for the reader and a uint8 wire-byte array for the gather
  kernels. A hit is a slot number. A miss is one ``preadv`` of that expert's byte
  range straight into the slot it lands in, then insert and evict. GGUF already
  stacks experts (one tensor per projection, ``blk.N.ffn_gate_exps.weight`` =
  ``[256 experts, 512, 2048]``), so one expert is a contiguous byte range and no
  repack is needed -- that is the whole gift, and it is why the reads are large and
  contiguous instead of latency-bound.

  *the leaf*. mlx-kquant's own switch leaf, with the file replaced by an arena: the
  engine's ``SwitchGLU`` hands over its expert ids and gets a row per id back, so
  all that changes is that the ids come to the host (they drive the LRU, so that is
  a sync) and go back as arena slots. Everything above the leaf is the engine's:
  the router, the shared expert, the attention, the sampler, the loop.

The dense part of the model is resident (attention, norms, router gates, the shared
expert, the embeddings); the routed experts are the 85 % that streams. Sampling, the
name map, the chat template and the report are ``tools/flow-poc.py``'s, imported here
so the two POCs stay comparable -- the ``sha256:`` row of the same command run twice
is the reference, and streaming is a *cache*, so the same command at two cache sizes
must print the same sha (that is the correctness gate; there is no full-resident run
of a 14 GB checkpoint on a 24 GB box).

    tools/flow-moe-poc.py MODEL.gguf "Tell me a short story" --temp 0
    tools/flow-moe-poc.py MODEL.gguf "Tell me a short story" --slots 32 --temp 0
    tools/flow-moe-poc.py MODEL.gguf "..." --engine mlx-vlm --cache-mb 1024

Sampling is the engine's own ``make_sampler``; ``--temp 0`` is deterministic and is
what the cache-size comparison should use. ``model.eval()`` is applied (the production
convention), so shas do not match ``tools/reference-poc.py``'s by design.
"""

import argparse
import fcntl as fcntl_mod
import hashlib
import importlib.util
import os
import shutil
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map_with_path

import mlx_kquant as kq
from mlx_kquant.codec_geometry import bytes_per_row
from mlx_kquant.nn import KQuantSwitchLinear, install_kquant_modules

from flow.gguf import logical_dims, pyval, tensor_offsets

# macOS's real cache knobs, from <sys/fcntl.h>: they are fcntl *commands*, not open
# flags (the BSD O_NOCACHE 0x0080 that open() takes is legacy and does nothing here --
# measured). Both are per-fd, so one fd serves every lane.
F_RDAHEAD, F_NOCACHE = 45, 48


def load_seam():
    """``tools/flow-poc.py`` as a module: the shared GGUF seam -- name map, config,
    the converter's conventions, the tokenizer shim, the engines, the report helpers.
    Only the hyphen in the filename keeps this from being a plain import."""
    path = Path(__file__).parent / "flow-poc.py"
    spec = importlib.util.spec_from_file_location("flow_poc", path)
    seam = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seam)
    return seam


# ------------------------------------------------------------------- the expert store
class ExpertStore:
    """A byte-budgeted LRU of routed experts, read straight off the GGUF.

    ``tensors`` maps each streamed GGUF tensor to ``(codec, logical_dims,
    bytes_per_expert)``; the arena it gets is ``(slots, out, bytes_per_row)``, which
    is why the per-expert range and the arena slot have to agree (asserted). Slots
    come from the budget split evenly across the tensors and capped at each tensor's
    table (``allocate``), so a bigger budget means more residency, not bigger arenas,
    and a budget past the corpus allocates the corpus.

    The arena is what the kernels reference, so the resident set *is* the arena and
    the engine's expert ids come back remapped to slots. The budget is the whole
    game: the reads are large and contiguous, and per-layer host resolution costs a
    sync -- which is why the leaf skips the host entirely when the arena is the whole
    table.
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
        measured +31% at 2 GB and +32% at 1 GB. The call that pays for it is the one that was
        going to wait anyway; the other two find their arena warm and read nothing. Off
        (--no-layer-resolve), each projection resolves and reads for itself.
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

    The call contract is the engines' (mlx-lm's and mlx-vlm's ``SwitchGLU`` both hand
    the leaf ``x`` and its per-row expert ids, sorted when they have enough rows to
    have sorted them): rows of ``x`` correspond one-to-one with rows of ``indices``,
    so resolving the ids to slots and keeping everything in the same order is the
    whole job. The ids have to reach the host to be resolved, and that is a sync --
    the per-layer tax the design measures at ~1-10 ms/token. When the arena *is* the
    whole table nothing needs the host and the leaf is mlx-kquant's again.
    """

    def __init__(self, n_experts, out_dims, in_dims, bias, codec, store, name):
        super().__init__(n_experts, out_dims, in_dims, bias, codec)
        self.store, self.tname, self.table = store, name, n_experts
        self.weight, self.view = store.wire(name)
        self.arena = self.weight.shape[0]               # slots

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
        return super().__call__(x, slots, sorted_indices=False, x_rows=x_rows)

    def in_fits(self, x, indices, x_rows):
        """The call routes to more experts than the arena holds -- an unchunked prefill
        does -- so run it in fits: gather at most an arena's worth of experts at a
        time, reading each one as its group comes up. The bytes read are the same; only
        the batching changes, and the rows stay in the order the call asked for."""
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
            fit = super().__call__(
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
    """Swap the streamed leaves for arena-backed ones. mlx-kquant's installer type-
    tests mlx-lm's switch classes and will not recognize mlx-vlm's, so this pass keys
    on the module path instead -- which is also what makes one implementation serve
    both engines. Returns the number of leaves swapped."""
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
def build(path, engine, template, ns):
    """GGUF in, (model, tokenizer, report) out. The model class is the engine's, the
    dense weights are mmap views, the routed experts are arenas, and the tokenizer is
    flow's. Everything above the leaves is the engine's too."""
    table = tensor_offsets(path)                        # the tensor table, header only
    streamed = {} if ns.no_stream else {
        n: info for n, info in table.items() if n.endswith(ns.stream_glob)}
    arrays, codecs, meta, shapes = kq.load_gguf(str(path), skip=list(streamed))
    cfg = poc.config_from_gguf(meta, shapes)

    if engine == "vllm-mlx":
        arch = importlib.import_module(f"mlx_lm.models.{arch_module(cfg)}")
        model = arch.Model(arch.ModelArgs.from_dict(cfg))
        prefix, strict = "language_model.", False      # mlx-lm's MoE class is prefixed
    else:
        arch = importlib.import_module(f"mlx_vlm.models.{arch_module(cfg)}")
        config = arch.ModelConfig.from_dict({
            "model_type": cfg["model_type"], "text_config": arch.TextConfig.from_dict(cfg),
            "vision_config": arch.VisionConfig.from_dict({})})
        model = arch.Model(config)                      # the vision tower stays lazy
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
    weights, per_tensor, stored = poc.weights_from_gguf(
        arrays, codecs, shapes, cfg, prefix, cfg.get("mtp_block"))
    n_kq = install_kquant_modules(model, per_tensor)
    n_stream = install_streaming(model, store, {
        poc.path_for(n, prefix): (n, codecs[n], logical_dims(shapes, n))
        for n in streamed}) if store else 0
    model.load_weights(weights, strict=strict)          # does not eval: views stay views
    model.eval()                                        # production convention

    # what landed where: every loaded path has to be a parameter, and the parameters
    # that were not loaded are exactly the arenas (the streamed leaves carry theirs)
    flat = dict(tree_flatten(model.parameters()))
    loaded = {k for k, _ in weights}
    assert not (loaded - set(flat)), sorted(loaded - set(flat))[:4]

    tok = poc.GGUFTokenizer(meta)
    if template != "auto":
        tok.chat_template = None if template == "off" else Path(template).read_text()
    if engine == "vllm-mlx":
        from mlx_lm.tokenizer_utils import TokenizerWrapper
    else:
        from mlx_vlm.tokenizer_utils import TokenizerWrapper
        from mlx_vlm.utils import StoppingCriteria

        if tok.eos_token_id is not None:
            tok.stopping_criteria = StoppingCriteria([tok.eos_token_id], tokenizer=tok)
    return model, TokenizerWrapper(tok), {
        "engine": engine, "modules": n_kq + n_stream, "tensors": len(weights),
        "stored": stored, "arch": cfg["model_type"],
        "mtp": cfg.get("mtp_block") is not None, "r": (
            cfg.get("linear_num_value_heads") or 0) // (cfg.get("linear_num_key_heads") or 1),
        "streamed": len(streamed),
        "stream_bytes": sum(i[1] for n, i in table.items() if n not in streamed),
        "store": store, "params": len(flat), "loaded": len(loaded),
        "unmatched": sorted(loaded - set(flat))[:4]}


MODULE = {"qwen35": "qwen3_5", "qwen35moe": "qwen3_5_moe", "qwen4exp": "qwen4_exp"}


def arch_module(cfg):
    """The engine's module holding the model class. The GGUF's architecture name is
    llama.cpp's spelling; mlx-lm and mlx-vlm spell the same architectures with
    underscores, and both have the dense and the MoE one."""
    return MODULE.get(cfg["model_type"].replace("_", ""), cfg["model_type"])


# --------------------------------------------------------------------- the streamed report
def metrics(size, load_s, run_, loader, ns):
    """The run's numbers, on stderr, so stdout stays the answer alone."""
    c, p = poc.chain(run_["ids"])
    sampler = "greedy" if ns.temp == 0 else (
        f"temp {ns.temp} top_k {ns.top_k} top_p {ns.top_p} min_p {ns.min_p}")
    seed = "random" if ns.seed is None else ns.seed
    rate = (run_["tokens"] - 1) / run_["decode_s"] if run_["decode_s"] and run_["tokens"] > 1 else 0.0
    store = loader["store"]
    rows = [("load:", f"{poc.human_bytes(size)} in {poc.human_seconds(load_s)}"),
            ("resident:", f"{poc.human_bytes(loader['stream_bytes'])} in {loader['loaded']}"
                          f" tensors, {loader['modules'] - loader['streamed']} kquant modules"),
            ("streamed:", f"{poc.human_bytes(streamed_bytes(store))} in {loader['streamed']}"
                          f" arenas at {slots_line(store)} slots, LRU"
                          f"{'/layer' if store.layer_resolve else '/projection'}, reads "
                          f"{'F_NOCACHE' if store.nocache else 'page cache'}"
                          f"{', wired' if ns.wire else ''}" if store else
                          "nothing -- everything resident, no store")]
    if store:
        calls = store.hit + store.miss
        rows.append(("store:", f"{store.hit}/{calls} hits "
                               f"({100 * store.hit / calls if calls else 0:.0f}%), "
                               f"{poc.human_bytes(store.bytes_read)} read in "
                               f"{poc.human_seconds(store.read_s)}"
                               + (f" [{100 * store.read_s / run_['decode_s']:.0f}% of decode]"
                                  if run_["decode_s"] else "")
                               + f", {store.resolves} resolves"))
    rows += [
        ("prefill:", f"{run_['prompt_tokens'] / run_['prefill_s'] if run_['prefill_s'] else 0:.1f}"
                     f" tok/s, {run_['prompt_tokens']} tokens "
                     f"in {poc.human_seconds(run_['prefill_s'])}"),
        ("decode:", f"{'>= ' if ns.temp else ''}{rate:.1f} tok/s, {run_['tokens']} tokens "
                    f"in {poc.human_seconds(run_['decode_s'])}"),
        ("peak:", f"{poc.human_bytes(mx.get_peak_memory())} MLX, "
                  f"{poc.human_bytes(poc.mem()[0])} RSS"),
        ("engine:", f"{loader['engine']} arch {loader['arch']} sampler {sampler} "
                    f"seed {seed} ctx {ns.ctx_size}"),
        ("loader:", f"kquant modules {loader['modules']} tensors {loader['tensors']} "
                    f"(r={loader['r']}{' mtp skipped' if loader['mtp'] else ''})"),
        ("chain:", f"{c} period {p} -> {'LOOPS' if c >= poc.GATE else 'COHERENT'} "
                   f"(gate >= {poc.GATE})"),
        ("sha256:", hashlib.sha256("".join(run_["texts"]).encode()).hexdigest()[:16])]
    if loader["unmatched"]:
        rows.append(("unmatched:", ", ".join(loader["unmatched"])))
    if run_["stopped"]:
        rows.append(("stopped:", f"ctrl-c after {run_['tokens']} tokens"))
    print(poc.gray("-" * shutil.get_terminal_size((80, 24)).columns), file=sys.stderr)
    for label, value in rows:
        print(poc.gray(f"{label:<{poc.WIDTH}} {value}"), file=sys.stderr)


def streamed_bytes(store):
    """What the arenas hold, in bytes -- the residency the budget bought."""
    return sum(t[2] * (len(store.hot[n]) + len(store.free[n]))
               for n, t in store.tensors.items()) if store else 0


def slots_line(store):
    """The arena sizes, which the budget derived unless --slots pinned them."""
    return "/".join(str(s) for s in sorted(
        {len(store.hot[n]) + len(store.free[n]) for n in store.tensors})) if store else "-"


# -------------------------------------------------------------------------- the streamed run
def main(argv=None):
    global poc
    poc = load_seam()

    ap = argparse.ArgumentParser(prog="tools/flow-moe-poc.py")
    ap.add_argument("model", help="the GGUF (a directory checkpoint has no seam here)")
    ap.add_argument("prompt", help="the prompt, or the user message")
    ap.add_argument("--engine", choices=("vllm-mlx", "mlx-vlm"), default="mlx-vlm")
    ap.add_argument("-c", "--ctx-size", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=None, help="default unlimited")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("-s", "--seed", type=int, default=None, help="default random")
    ap.add_argument("--chat-template", default="auto",
                    help="auto (from the model), off (raw prompt), or a template path")
    ap.add_argument("--guard", type=int, default=5_000,
                    help="RSS ceiling in MB; shouts on stderr, never kills")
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
                         "misses in one batch; the A/B, worth +31 pct at 2 GB and +32 pct at 1 GB")
    ap.add_argument("--nocache", action="store_true",
                    help="read misses through fcntl F_NOCACHE (48) + no readahead: the "
                         "arena is the cache, not the page cache")
    ap.add_argument("--wire", action="store_true",
                    help="put the arenas in Metal's residency set (macOS 15+)")
    ns = ap.parse_args(list(argv) if argv is not None else None)

    if ns.seed is not None:
        mx.random.seed(ns.seed)

    path = Path(ns.model).expanduser()
    t0 = poc.now()
    model, tok, loader = build(path, ns.engine, ns.chat_template, ns)
    load_s = poc.now() - t0
    ns.rss_after_load = poc.mem()[1]

    runner = (poc.VllmMlx if ns.engine == "vllm-mlx" else poc.MlxVlm)(model, tok)
    source = "template" if tok.chat_template else "raw"
    stream = (f"{loader['streamed']} arenas, {ns.cache_mb} MB budget"
              if loader["store"] else "off (everything resident)")
    print(f"model:   {path}\nengine:  {ns.engine} (gguf seam)\nstream:  {stream}"
          f"\ntemplate: {ns.chat_template} -> {source}\nsampler: "
          f"{'greedy' if ns.temp == 0 else f'temp {ns.temp}'}   seed: "
          f"{'random' if ns.seed is None else ns.seed}\n", file=sys.stderr)
    prompt = (tok.apply_chat_template([{"role": "user", "content": ns.prompt}],
                                      add_generation_prompt=True, tokenize=False)
              if source == "template" else ns.prompt)

    run_ = poc.run(ns.engine, runner, tok, prompt, ns)
    metrics(poc.checkpoint_size(path), load_s, run_, loader, ns)
    return 130 if run_["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
