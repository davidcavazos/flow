"""The layout ops: what happens to a tensor's bytes on its way into the tree.

The tables live in ``flow/formats/gguf/models/<arch>.py`` as data -- ``{suffix: op}``, where an
op is ``(name, *params)``. This module is the interpreter and the pass that runs it: the ops run in
mlx on the file's own bytes, graph nodes on mmap views, nothing materialized. Nothing here knows
where the bytes came from -- a format hands :func:`weights_of` arrays and their codecs -- so the
whole pass is shared by every format that has a name map.

The first thing the pass does is :func:`unstack`, which cuts apart the tensors a file stacks several
of into one -- the inverse of ``FUSED``.

``reorder`` is the one with a rule about *where* it runs: on a quantized tensor, a row is a whole
quant block (so the row axis is free) but a column is one element of a block (the packed axis is
not). A reorder on the packed axis of a quantized tensor therefore runs in the leaf, on the
activation -- ``models/<arch>.py`` says which axis, and ``needs_values``/``packed_axis`` tell the
pass which side of that line a tensor is on.
"""


import mlx.core as mx
from mlx_kquant.codec_geometry import CODEC_GEOMETRY, GATHER_ONLY_CODECS

from .dtypes import bytes_per_row

__all__ = ["bytes_per_row", "logical_in",
           "deinterleave_index", "packed_axis", "needs_values",
           "reorder_index", "run_ops", "unstack", "weights_of", "fused_order", "ops_suffix",
           "normalize_rows"]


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


def deinterleave_index(rows: int, n_head: int) -> list:
    """The row permutation that undoes llama.cpp's Q/K rope permutation: the converter interleaves
    each head's two halves (conversion/llama.py, ``LlamaModel.permute``), so undoing it takes every
    other row of each half."""
    per, half = rows // n_head, rows // n_head // 2
    return [h * per + (o % half) * 2 + o // half for h in range(n_head) for o in range(per)]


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
        elif kind == "deinterleave":
            value = mx.take(value, mx.array(deinterleave_index(value.shape[0], op[1]),
                                           dtype=mx.int32), axis=0)
        elif kind == "reshape_row":
            # a 1-output Linear: older converters store it flat (N,), master stores (1, N)
            if value.ndim == 1:
                value = value.reshape(1, *value.shape)
        elif kind == "log_negate":
            value = mx.log(-value)                      # the gate, stored as -exp(A_log)
        elif kind == "minus_one":
            value = value - 1                           # a gamma the converter stored as 1 + w
        elif kind == "reorder":
            value = mx.take(value, mx.array(reorder_index(op), dtype=mx.int32), axis=op[1])
        else:
            raise ValueError(f"op {kind!r} is not wired")
    return value


def normalize_rows(model, weights: dict, per_tensor: dict, rename: dict | None = None) -> dict:
    """Restore flat one-output Linear rows using the target module's shape.

    Some converters write a ``[N]`` weight where the tree expects ``[1, N]``. This is a layout
    normalization, not a trace-derived op: reshape only when the target shape proves that contract.
    For a per-tensor codec, the flat value is packed bytes, so ``logical_in`` recovers the logical
    input width before comparing it with the target. Other shapes are left alone; a mismatch on a
    one-output target is an error rather than a silent bad load.
    """
    from mlx.utils import tree_flatten
    targets = {path: tuple(value.shape) for path, value in tree_flatten(model.parameters())}
    rename = rename or {}
    for path, value in list(weights.items()):
        if value.ndim != 1:
            continue
        canonical = rename.get(path, path)
        target = targets.get(canonical, targets.get(path))
        if target is None or len(target) != 2 or target[0] != 1:
            continue
        codec = per_tensor.get(path, per_tensor.get(canonical))
        if codec is None:
            codec = per_tensor.get(path + ".weight", per_tensor.get(canonical + ".weight"))
        try:
            width = logical_in(codec, value.shape[0]) if codec else value.shape[0]
        except (KeyError, ValueError) as e:
            raise ValueError(f"{path}: cannot normalize quantized flat row with {codec!r}") from e
        if width != target[1]:
            raise ValueError(
                f"{path}: flat wire width {width} does not match target shape {target}")
        weights[path] = value.reshape(1, value.shape[0])
    return weights


def unstack(mapping, arrays, codecs, stacked) -> tuple:
    """A tensor the file stacks several model tensors into, cut into them: the wire bytes are sliced
    along the row axis and each slice goes on as an ordinary tensor under its own name, so it takes
    its own ops and lands where its own path says. Every codec keeps its scales inside the wire
    bytes, so a row cut leaves the codec whole and there is nothing to re-derive. The stacked tensor
    itself lands nowhere and leaves the mapping.
    """
    if not stacked:
        return mapping, arrays, codecs
    mapping, arrays, codecs = dict(mapping), dict(arrays), dict(codecs)
    for name, parts in stacked.items():
        wire, codec = arrays.pop(name, None), codecs.pop(name, None)
        mapping.pop(name, None)
        if wire is None:
            continue
        rows = 0
        for part in parts:
            index = slice(rows, rows + part.rows)
            arrays[part.name] = (wire[:, index] if part.axis == 1 else wire[index])
            mapping[part.name] = (part.target, part.ops)
            if codec:
                codecs[part.name] = codec
            rows += part.rows
        if rows != wire.shape[part.axis]:
            raise ValueError(f"{name}: its slices take {rows} of {wire.shape[part.axis]} "
                             f"on axis {part.axis}")
    return mapping, arrays, codecs


def weights_of(mapping, arrays, codecs, fused: dict | None = None, skip=(), stacked=None) -> tuple:
    """``(weights, codecs per leaf, perms)`` -- the mapping's ops run in mlx on the file's own bytes.
    The store's names get no array. A quantized tensor whose op needs its values is the one that
    leaves the wire (decoded no wider than the codec's own values are); every other keeps its bytes.
    ``perms`` names the landings whose reorder the wire cannot do, so the leaf applies it to the
    activation.

    ``mapping`` is ``{file name: (tree path, ops)}``, ``arrays``/``codecs`` what the format's reader
    produced for those names, ``fused`` the architecture's row order for the fused landings, and
    ``skip`` the names the stores own -- the store reads those byte ranges itself, so the only thing
    done for them here is leaving them out. ``stacked`` is :func:`unstack`'s input, run first.
    """
    mapping, arrays, codecs = unstack(mapping, arrays, codecs, stacked)
    skip, fused = set(skip or ()), fused or {}
    weights, per_tensor, perms, sources = {}, {}, {}, {}
    for name, (path, mapping_ops) in mapping.items():
        if name not in arrays or name in skip:
            continue
        sources.setdefault(path, []).append(name)
        # a quantized tensor is one tensor on the wire and two arrays in the loader: mlx-kquant splits
        # the block into the wire bytes and their scales, and its leaf wants both
        companion = f"{name.rsplit('.', 1)[0]}.scales"
        if companion in arrays and not needs_values(mapping_ops, codecs.get(name)):
            weights[(path[: -len(".weight")] + ".scales") if path.endswith(".weight")
                    else f"{path}.scales"] = arrays[companion]
    for path, group in sources.items():
        group = fused_order(fused, path, group)
        group_ops = mapping[group[0]][1]
        values = [arrays[n] for n in group]
        if any(needs_values(group_ops, codecs.get(n)) for n in group):
            values = [kq.dequantize(v, arrays[f"{n.rsplit('.', 1)[0]}.scales"], codecs[n],
                                    dtype=mx.bfloat16 if codecs[n] in GATHER_ONLY_CODECS
                                    else mx.float16)
                      if n in codecs and codecs[n] in CODEC_GEOMETRY else v
                      for v, n in zip(values, group)]
        # a fused landing is rows: the module's weight is [out, in] and the converter joins the parts
        value = values[0] if len(values) == 1 else mx.concatenate(values, axis=0)
        quantized = any(codecs.get(n) for n in group)
        for n in group:
            if codecs.get(n) and not needs_values(group_ops, codecs[n]):
                per_tensor[path if path.endswith(".weight") else f"{path}.weight"] = codecs[n]
        # the permuted landings keep their bytes on the wire and move the permutation to the
        # activation: the row axis is the leaf's output, the packed axis its input -- and the input
        # takes the inverse, so every block still meets the column it was quantized against
        reorder = next((o for o in group_ops if o[0] == "reorder"), None)
        if reorder is not None and quantized and not needs_values(group_ops, codecs[group[0]]):
            idx = reorder_index(reorder)
            codec = codecs[group[0]]
            if reorder[1]:      # the packed axis: permute the input, with the inverse permutation
                perms[path] = (value.shape[0], logical_in(codec, value.shape[-1]), codec,
                               sorted(range(len(idx)), key=idx.__getitem__), None)
            else:
                perms[path] = (value.shape[0], logical_in(codec, value.shape[-1]), codec,
                               None, idx)
        weights[path] = run_ops(value, group_ops, quantized=quantized) if group_ops else value
    return weights, per_tensor, perms


def fused_order(fused: dict, path: str, group: list) -> list:
    """The parts of a fused landing, in the order the module wants the rows -- the converter's order,
    which is not the file's."""
    if len(group) < 2:
        return group
    order = next((v for k, v in fused.items() if path.endswith(k)), None)
    return sorted(group, key=lambda n: order.index(ops_suffix(n))) if order else group


def ops_suffix(name: str) -> str:
    """A tensor's name without its layer number -- the key the architecture's tables are written in."""
    return "." + name.split(".", 2)[2] if name.startswith("blk.") else name
