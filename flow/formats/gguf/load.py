"""Load a GGUF: the reader (mlx-kquant over the file's bytes) and the format's leaves.

Everything that is not about the file lives in the generic layer: the tree comes from :mod:`flow.runtime.tree`,
the name map's ops run through :func:`flow.runtime.ops.weights_of`, the leaf swaps are :mod:`flow.runtime.leaves`' and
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
from flow.engine import Model, Unsupported
from flow.tokenizer import Processor

from . import models, vision


def load(spec, options: dict | None = None) -> Model:
    options = options or {}
    _module, _config, model = tree.build(spec.model_type, mtp.target_config(spec, options), spec.arch)

    # mlx-kquant's loader once per file, skipping only the names the stores own -- a kind whose
    # budget covers its whole set stays resident and loads through the ordinary path
    skip = stream.Pool(spec, options).loader_skip()
    arrays, codecs = {}, {}
    for path in spec.files:
        a, c, _meta, _shapes = kq.load_gguf(str(path), True, skip)
        arrays |= a
        codecs |= c

    # the name map, from the spec -- and the model's own sanitize for the last hop, so the loader and
    # the leaf swaps cannot disagree about where a tensor lands. The MTP block is left out: the
    # drafter maps it into its own tree (flow.runtime.mtp), and the main tree has no modules for it.
    mtp_names = set(spec.mtp.names)
    weights, per_tensor, perms = ops.weights_of(
        {ref.name: (ref.target, ref.ops) for ref in spec.tensors.values()
         if ref.name not in mtp_names}, arrays, codecs,
        getattr(models.get(spec.arch), "FUSED", {}), skip,
        {ref.name: ref.slices for ref in spec.tensors.values()
         if ref.slices and ref.name not in mtp_names})
    rename = {}
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
        rename = {p: next(iter(model.sanitize({p: mx.zeros(1)})), p)
                  for p in sorted(set(per_tensor) | set(perms))}
        per_tensor = {rename.get(p, p): c for p, c in per_tensor.items()}
        perms = {rename.get(p, p): v for p, v in perms.items()}

    # A flat one-output weight is normalized against the actual target module, including packed
    # per-tensor codecs. This replaces architecture-specific reshape_row curation.
    ops.normalize_rows(model, weights, per_tensor, rename)

    # mlx-kquant's installer keys on mlx-lm's classes and will not see mlx-vlm's tree, so the leaf
    # swaps key on the module path -- and they run after it, on the leaves it built
    install_kquant_modules(model, {(p if p.endswith(".weight") else f"{p}.weight"): c
                                   for p, c in per_tensor.items()})
    leaves.install_switches(model, per_tensor)
    leaves.install_reordered(model, perms)

    # the vision tower, per the vision setting: auto loads the mmproj beside the model, on forces
    # it (an error when there is none), off skips it, a PATH loads that file
    vpath = stream.vision_path(spec, options)
    if vpath:
        weights.update(vision.load(vpath))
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
                                 f"{human_bytes(spec.mtp.bytes)}"))
    # strict=False lets a checkpoint carry tensors the model has no module for, so it cannot also be
    # the thing that hides a name that matched nothing. A tensor that matches nothing is dropped and
    # the model answers wrongly in silence, so this refuses instead: a fact tensor (rope_freqs, read
    # by the config, never a weight) is expected to miss, anything else is a placement bug.
    flat = dict(tree_flatten(model.parameters()))
    facts = getattr(models.get(spec.arch), "FACTS", ())
    missed = [k for k, v in weights.items()
              if k not in flat and v.shape != (1,)
              and not any(k.endswith(s) for s in facts)]   # sanitize may re-prefix a fact's path
    if missed:
        raise Unsupported(
            f"{spec.path.name}: {len(missed)} weights matched no module and would be dropped "
            f"({', '.join(sorted(missed)[:4])}) -- flow does not place these tensors; fix the "
            f"name map / load handling for {spec.arch}")
    # the weights are graph nodes on the loader's views, so the dicts that hold those views outlive
    # the loader: dropped here, the views die and the modules read the file's raw bytes instead
    return Model(spec=spec, model=model, tokenizer=Processor(spec.tokenizer), stores=stores,
                 keep=(arrays, codecs, weights), drafter=drafter, drafter_kind=drafter_kind or "mtp",
                 drafter_keep=drafter_keep)