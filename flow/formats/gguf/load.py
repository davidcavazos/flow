"""Load a GGUF: mlx-kquant reads the wire bytes, the name map places them, mlx-vlm's tree holds them.

The path the proof of concept took, in order: the tree (mlx-vlm's own, through :mod:`flow.tree`);
mlx-kquant's loader for the resident set (zero-copy mmap views plus the codecs); the name map's ops
run on those bytes in mlx; mlx-kquant's installer for the resident leaves and flow's for the streamed
and the permuted; mlx-vlm's own ``sanitize`` for the last name hop -- norms, conv layout, expert
un-fusing. Nothing is dequantized and nothing stored is copied.

The streamed tensors get no array: they get an arena, and the store reads them a row at a time. The
budgets are the caller's, so they come in through ``options``.
"""

import math

import mlx.core as mx
import mlx_kquant as kq
from mlx.utils import tree_flatten
from mlx_kquant.codec_geometry import CODEC_GEOMETRY
from mlx_kquant.nn import install_kquant_modules

from flow import ops, tree, util
from flow.model import Model
from flow.store import Store
from flow.tokenizer import Processor

from . import leaves, models


def load(spec, options: dict | None = None) -> Model:
    options = options or {}
    if options.get("memory_limit_gb"):
        mx.set_memory_limit(int(options["memory_limit_gb"] * 1e9))        # before anything allocates
    module, config, model = tree.build(spec.model_type, spec.config, spec.arch)

    # the store, for the tensors the spec says stream and the caller gave a budget to
    store = None
    if spec.streamed and not options.get("no_stream"):
        store = Store({n: spec.tensors[n] for n in spec.streamed}, top_k(spec),
                      budgets(spec, options), min_slots=options.get("min_slots", 16),
                      threads=options.get("threads", 8))
    # which leaves get swapped, and for what: the store's, or -- with no store -- mlx-kquant's own
    # resident leaf. mlx-kquant's installer type-tests mlx-lm's classes and will not see mlx-vlm's,
    # so this pass is what makes mlx-vlm's tree read the file's wire bytes the same way everywhere
    swaps = {ref.target: (name, ref.dtype, ref.shape, 0)
             for name, ref in spec.tensors.items() if store and name in spec.streamed}

    # weights: mlx-kquant's loader once per file, skipping the names the store owns
    skip = list(spec.streamed) if store else []
    arrays, codecs = {}, {}
    for path in spec.files:
        a, c, _meta, _shapes = kq.load_gguf(str(path), True, skip)
        arrays |= a
        codecs |= c

    # the name map, from the spec -- and the model's own sanitize for the last hop, so the loader and
    # the leaf swaps cannot disagree about where a tensor lands
    mapping = {ref.name: (ref.target, ref.ops) for ref in spec.tensors.values()}
    weights, per_tensor, perms = weights_of(mapping, arrays, codecs, config, spec.arch,
                                            set(spec.streamed) if store else ())
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
        rename = {p: next(iter(model.sanitize({p: mx.zeros(1)})), p)
                  for p in sorted(set(per_tensor) | set(swaps) | set(perms))}
        per_tensor = {rename.get(p, p): c for p, c in per_tensor.items()}
        swaps = {rename.get(p, p): v for p, v in swaps.items()}
        perms = {rename.get(p, p): v for p, v in perms.items()}

    # mlx-kquant's installer keys on mlx-lm's classes and will not see mlx-vlm's tree, so the leaf
    # swaps key on the module path -- and they run after it, on the leaves it built
    n_kq = install_kquant_modules(model, {(p if p.endswith(".weight") else f"{p}.weight"): c
                                          for p, c in per_tensor.items()})
    if store:
        shards_for(spec, model, swaps)
    n_perm = leaves.install_reordered(model, perms)
    n_stream = leaves.install(model, swaps, store)

    model.load_weights(list(weights.items()), strict=False)
    model.eval()
    if store:
        store.wire()
    # strict=False lets a checkpoint carry tensors the model has no module for, so it cannot also be
    # the thing that hides a name that matched nothing
    flat = dict(tree_flatten(model.parameters()))
    missed = [k for k, v in weights.items() if k not in flat and v.shape != (1,)]
    if missed:
        util.tick_off(f"warn: {len(missed)} weights matched no module -- "
                      + ", ".join(sorted(missed)[:4]))
    util.tick_off(f"loaded: {len(weights)} tensors, {n_kq} kquant modules ({n_perm} permuted), "
                  f"{n_stream} streaming")
    # the weights are graph nodes on the loader's views, so the dicts that hold those views outlive
    # the loader: dropped here, the views die and the modules read the file's raw bytes instead
    return Model(spec=spec, model=model, tokenizer=Processor(spec.tokenizer), store=store,
                 keep=(arrays, codecs, weights))


def top_k(spec) -> int:
    return int(spec.summary()["experts_per_token"] or 1)


def kinds(spec) -> dict:
    """``{streamed name: budget kind}``, from the architecture's STREAMED table."""
    table = getattr(models.get(spec.arch), "STREAMED", {})
    return {name: next(k for s, k in table.items() if name.endswith(s))
            for name in spec.streamed}


def budgets(spec, options: dict) -> dict:
    """Bytes each streamed tensor may keep -- the PLE table answers to the PLE budget, the rest to
    the MoE budget. A tensor with no budget gets no arena: every lookup reads the file."""
    kinds_ = kinds(spec)
    return {name: int(options.get(f"{kinds_[name]}_cache_gb", 0) * 1e9)
            for name in spec.streamed}


def ops_suffix(name: str) -> str:
    return "." + name.split(".", 2)[2] if name.startswith("blk.") else name


def shards_for(spec, model, swaps: dict) -> None:
    """One tensor, many leaves: mlx-vlm keeps the n-gram table split into shards so a lookup touches
    only the shards its indices fall in, and each leaf owns a slice of the rows -- so each leaf is
    told where its slice starts and the store keeps the whole tensor's ranges."""
    table = getattr(models.get(spec.arch), "STREAMED", {})
    suffix = next((s for s, kind in table.items() if kind == "ple"), None)
    if suffix is None:
        return
    key = next((k for k, v in swaps.items() if v and v[0].endswith(suffix)), None)
    if key is None:
        return
    name = swaps[key][0]        # the file's name, which the store reads
    container = next((p.rsplit(".shards.", 1)[0] for p, _ in tree_flatten(model.leaf_modules())
                      if ".shards." in p), None)
    if container is None:
        return
    params = dict(tree_flatten(model.parameters()))
    run = 0
    for p in sorted((p for p in params if p.startswith(container)), key=lambda p: int(p.split(".")[-2])):
        swaps[p] = (name, spec.tensors[name].dtype, tuple(params[p].shape), run)
        run += params[p].shape[0]
    assert run == spec.tensors[name].shape[0], (run, spec.tensors[name].shape[0])
    swaps.pop(key, None)        # many leaves, not one


def weights_of(mapping, arrays, codecs, config, arch: str, skip=()) -> tuple:
    """``(weights, codecs per leaf, perms)`` -- the mapping's ops run in mlx on the file's own bytes.
    The store's names get no array. A quantized tensor whose op needs its values is the one that
    leaves the wire (decoded no wider than the codec's own values are); every other keeps its bytes.
    ``perms`` names the landings whose reorder the wire cannot do, so the leaf applies it to the
    activation."""
    skip = set(skip or ())
    weights, per_tensor, perms, sources = {}, {}, {}, {}
    for name, (path, mapping_ops) in mapping.items():
        if name not in arrays or name in skip:
            continue
        sources.setdefault(path, []).append(name)
        # a quantized tensor is one tensor on the wire and two arrays in the loader: mlx-kquant splits
        # the block into the wire bytes and their scales, and its leaf wants both
        companion = f"{name.rsplit('.', 1)[0]}.scales"
        if companion in arrays and not ops.needs_values(mapping_ops, codecs.get(name)):
            weights[(path[: -len(".weight")] + ".scales") if path.endswith(".weight")
                    else f"{path}.scales"] = arrays[companion]
    fused = getattr(models.get(arch), "FUSED", {})
    for path, group in sources.items():
        group = fused_order(fused, path, group)
        group_ops = mapping[group[0]][1]
        values = [arrays[n] for n in group]
        if any(ops.needs_values(group_ops, codecs.get(n)) for n in group):
            values = [kq.dequantize(v, arrays[f"{n.rsplit('.', 1)[0]}.scales"], codecs[n],
                                    dtype=mx.bfloat16 if codecs[n] in ops.GATHER_ONLY else mx.float16)
                      if n in codecs and codecs[n] in ops.CODEC_GEOMETRY else v
                      for v, n in zip(values, group)]
        # a fused landing is rows: the module's weight is [out, in] and the converter joins the parts
        value = values[0] if len(values) == 1 else mx.concatenate(values, axis=0)
        quantized = any(codecs.get(n) for n in group)
        for n in group:
            if codecs.get(n) and not ops.needs_values(group_ops, codecs[n]):
                per_tensor[path if path.endswith(".weight") else f"{path}.weight"] = codecs[n]
        # the permuted landings keep their bytes on the wire and move the permutation to the
        # activation: the row axis is the leaf's output, the packed axis its input -- and the input
        # takes the inverse, so every block still meets the column it was quantized against
        reorder = next((o for o in group_ops if o[0] == "reorder"), None)
        if reorder is not None and quantized and not ops.needs_values(group_ops, codecs[group[0]]):
            idx = ops.reorder_index(reorder)
            codec = codecs[group[0]]
            if reorder[1]:      # the packed axis: permute the input, with the inverse permutation
                perms[path] = (value.shape[0], ops.logical_in(codec, value.shape[-1]), codec,
                               sorted(range(len(idx)), key=idx.__getitem__), None)
            else:
                perms[path] = (value.shape[0], ops.logical_in(codec, value.shape[-1]), codec,
                               None, idx)
        weights[path] = ops.run_ops(value, group_ops, quantized=quantized) if group_ops else value
    return weights, per_tensor, perms


def fused_order(fused: dict, path: str, group: list) -> list:
    """The parts of a fused landing, in the order the module wants the rows -- the converter's order,
    which is not the file's."""
    if len(group) < 2:
        return group
    order = next((v for k, v in fused.items() if path.endswith(k)), None)
    return sorted(group, key=lambda n: order.index(ops_suffix(n))) if order else group
