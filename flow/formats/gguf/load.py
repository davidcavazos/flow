"""Load a GGUF: the reader (mlx-kquant over the file's bytes) and the format's leaves.

Everything that is not about the file lives in the generic layer: the tree comes from :mod:`flow.tree`,
the name map's ops run through :func:`flow.ops.weights_of`, the leaf swaps are :mod:`flow.leaves`' and
the streaming is :mod:`flow.runtime.stream`'s. What is left here is the two things only a GGUF can answer --
where the arrays and their codecs come from, and which leaf classes a ggml codec needs.

The path, in order: mlx-kquant's loader for the resident set (zero-copy mmap views plus the codecs),
the name map's ops on those bytes in mlx, mlx-kquant's installer for the resident leaves and flow's
for the permuted ones, and mlx-vlm's own ``sanitize`` for the last name hop -- norms, conv layout,
expert un-fusing. Nothing is dequantized and nothing stored is copied.

The streamable tensors get no array in the tree: the store reads their byte ranges itself, so the only
thing the loader does for them is leave them out of the reader's pass.
"""

import mlx.core as mx
import mlx_kquant as kq
from mlx.utils import tree_flatten
from mlx_kquant.nn import install_kquant_modules

from flow import log
from flow.runtime import leaves, mtp, ops, stream, tree
from flow.util import human_bytes
from flow.engine import Model
from flow.tokenizer import Processor

from . import models, vision


def load(spec, options: dict | None = None) -> Model:
    options = options or {}
    _module, _config, model = tree.build(spec.model_type, mtp.target_config(spec, options), spec.arch)

    # mlx-kquant's loader once per file, skipping only the names the stores own -- a kind whose
    # budget covers its whole set stays resident and loads through the ordinary path
    skip = sorted(stream.streaming(spec, options)) if not options.get("no_stream") else []
    arrays, codecs = {}, {}
    for path in spec.files:
        a, c, _meta, _shapes = kq.load_gguf(str(path), True, skip)
        arrays |= a
        codecs |= c

    # the name map, from the spec -- and the model's own sanitize for the last hop, so the loader and
    # the leaf swaps cannot disagree about where a tensor lands. The MTP block is left out: the
    # drafter maps it into its own tree (flow.mtp), and the main tree has no modules for it.
    mtp_names = set(spec.mtp.get("names", ()))
    weights, per_tensor, perms = ops.weights_of(
        {ref.name: (ref.target, ref.ops) for ref in spec.tensors.values()
         if ref.name not in mtp_names}, arrays, codecs,
        getattr(models.get(spec.arch), "FUSED", {}), skip,
        {ref.name: ref.slices for ref in spec.tensors.values()
         if ref.slices and ref.name not in mtp_names})
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
        rename = {p: next(iter(model.sanitize({p: mx.zeros(1)})), p)
                  for p in sorted(set(per_tensor) | set(perms))}
        per_tensor = {rename.get(p, p): c for p, c in per_tensor.items()}
        perms = {rename.get(p, p): v for p, v in perms.items()}

    # mlx-kquant's installer keys on mlx-lm's classes and will not see mlx-vlm's tree, so the leaf
    # swaps key on the module path -- and they run after it, on the leaves it built
    n_kq = install_kquant_modules(model, {(p if p.endswith(".weight") else f"{p}.weight"): c
                                          for p, c in per_tensor.items()})
    n_perm = leaves.install_reordered(model, perms)

    # the vision tower, from the mmproj file beside the model when there is one
    if spec.vision.get("path"):
        weights.update(vision.load(spec.vision["path"]))
    model.load_weights(list(weights.items()), strict=False)
    model.eval()
    stores = stream.setup(model, spec, options, leaves)
    # the MTP drafter, when the flag resolves to one: the same arrays, mapped into its own tree
    drafter = drafter_kind = None
    drafter_keep = None
    loaded = mtp.load(spec, options, arrays, codecs)
    if loaded:
        drafter, drafter_kind, drafter_keep = loaded
        log.info(log.line("mtp", f"{spec.path.stem} -- {drafter_kind} drafter, "
                                 f"{human_bytes(spec.mtp.get('bytes', 0))}"))
    # strict=False lets a checkpoint carry tensors the model has no module for, so it cannot also be
    # the thing that hides a name that matched nothing
    flat = dict(tree_flatten(model.parameters()))
    missed = [k for k, v in weights.items() if k not in flat and v.shape != (1,)]
    if missed:
        log.warning(log.line("warn", f"{spec.path.stem} -- {len(missed)} weights matched no "
                                     f"module ({', '.join(sorted(missed)[:4])})"))
    which = f"streaming {', '.join(sorted(stores))}" if stores else "nothing streamed"
    log.info(log.line("loaded", f"{len(weights)} tensors, {n_kq} kquant modules "
                                f"({n_perm} permuted), {which}"))
    # the weights are graph nodes on the loader's views, so the dicts that hold those views outlive
    # the loader: dropped here, the views die and the modules read the file's raw bytes instead
    return Model(spec=spec, model=model, tokenizer=Processor(spec.tokenizer), stores=stores,
                 keep=(arrays, codecs, weights), drafter=drafter, drafter_kind=drafter_kind or "mtp",
                 drafter_keep=drafter_keep)