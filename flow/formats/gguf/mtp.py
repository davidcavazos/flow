"""The GGUF MTP drafter: the file's nextn block into a built drafter module.

llama.cpp stores the MTP block as the layer after the decoder stack -- ``blk.{n}.*`` under the main
table's names, ``blk.{n}.nextn.*`` for the fusion and head -- so the map is the main one with the
layer index zeroed, plus the arch file's nextn exceptions. Nothing is repacked: the wire bytes go
into kquant leaves, and the one tensor the drafter wants split (``eh_proj``, the fused
embedding+hidden projection) is small enough to dequantize and cut in two.
"""

import mlx.core as mx
import mlx_kquant as kq
from mlx_kquant.nn import install_kquant_modules

from flow.runtime import leaves, mtp, ops
from flow.spec import Slice

from . import models


def fill(drafter, spec, arrays, codecs) -> tuple:
    """Map the file's MTP tensors into the drafter and load them. ``(drafter, keep)``."""
    module = models.get(spec.arch)
    prefix = f"blk.{spec.config['num_hidden_layers']}."
    table, op_table = module.NAME_MAP, module.OPS
    split, mtp_split = getattr(module, "SPLIT", {}), getattr(module, "MTP_SPLIT", {})
    special, fused = getattr(module, "MTP_SPECIAL", {}), getattr(module, "FUSED", {})
    rows_of = getattr(module, "split_rows", lambda _suffix, _config: 0)

    mapping, stacked = {}, {}
    for name in sorted(spec.mtp["names"]):
        if not name.startswith(prefix):
            continue
        base = name[len(prefix):]
        if base in mtp_split:
            continue                            # dequantized and split below
        if base in special:
            target, op = special[base]
            mapping[name] = (target, (op,) if op else ())
            continue
        suffix = "." + base
        if suffix in split:
            parts = []
            for landing in split[suffix]:
                sliced = name[: -len(suffix)] + landing
                parts.append(Slice(name=sliced, target="layers.0" + table[landing],
                                   ops=(op_table[landing],) if landing in op_table else (),
                                   rows=rows_of(landing, spec.config)))
            stacked[name] = tuple(parts)
            continue
        if suffix in table:
            mapping[name] = ("layers.0" + table[suffix],
                             (op_table[suffix],) if suffix in op_table else ())

    weights, per_tensor, perms = ops.weights_of(mapping, arrays, codecs, fused, (), stacked)
    assert not perms, "the MTP block carries no packed-axis reorder"

    # the fused input projection (llama.cpp: mm(eh_proj, [enorm(e); hnorm(h)])) -- small, so
    # densify and cut along the input into the drafter's Linear(s): two for the
    # hyper-connection head (fc_embedding | fc_hidden), one for the single-fc architecture.
    # Only a quantized file carries a codec; an unquantized one (bf16/f32) is already dense
    for name, targets in ((prefix + k, v) for k, v in mtp_split.items()):
        wire = arrays.get(name)
        if wire is None:
            continue
        if codecs.get(name) is not None:
            wire = kq.dequantize(wire, arrays.get(name[: -len(".weight")] + ".scales"),
                                 codecs[name], dtype=mx.bfloat16)
        width = wire.shape[1] // len(targets)
        for i, target in enumerate(targets):
            weights[target] = wire[:, i * width:(i + 1) * width]

    install_kquant_modules(drafter, per_tensor)          # the 2-D Linears
    n_sw = leaves.install_switches(drafter, per_tensor)  # the 3-D expert stacks
    drafter.load_weights(list(weights.items()), strict=False)
    drafter.eval()
    return drafter, (arrays, codecs, weights, n_sw)


def load(spec, settings, arrays=None, codecs=None):
    """The plugin's answer to :func:`flow.runtime.mtp.load`: a built, filled drafter."""
    drafter = mtp.build(spec)
    drafter, keep = fill(drafter, spec, arrays or {}, codecs or {})
    return drafter, mtp.kind_for(spec), keep