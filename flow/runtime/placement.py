"""Would this file load into the tree it claims to? Checked at inspect, from the header alone.

A tiny-random checkpoint is self-consistent with its own config, so a fact that lives only in the
file -- a rope tensor, a tie by absence, a fused stack at a real shape -- is never contradicted and
a load that drops it still passes. This phase cross-checks the three things inspect already knows
against each other, before any weight is read:

* **forward** -- every weight tensor's landing is a module the tree has. A tensor that matches no
  module is dropped at load (``strict=False``), and a dropped tensor is a silent wrong answer.
* **reverse** -- every module the tree has is fed by a tensor. A module fed nothing stays randomly
  initialized; from the outside that is gibberish, and it is invisible until the two sets are
  compared.
* **facts** -- a tensor or metadata key that states a config value is consumed by the config, and
  the config agrees with what the file states (rope against ``rope_freqs``, tie against
  ``output.weight``).
* **stacks** -- a stacked tensor's slices take exactly its rows, checked against the file's own
  shape, so a ``split_rows`` that is only right at one shape is caught here. (Norm conventions are
  *not* heurized: an RMSNorm gamma legitimately clusters at 1.0, so values cannot tell an offset
  storage from a normal one -- that stays an architecture rule.)

The tree is built as a **skeleton**: the file's own config with the dimensions shrunk, so every
parameter *path* the architecture has is materialized at a few kilobytes. Paths depend on the
structure (layer count, layer types, expert count, shard count), not on the widths, so a skeleton
carries the real path set. Anything a module cannot be fed from the file -- the vision tower (a GGUF
carries it in a separate mmproj), the MTP block (the drafter owns it), config-backed buffers -- is
named in the arch module's ignore sets and is not a gap.

A gap here means the model will not load correctly, so it is not supported.
"""

import copy
import re

from mlx.utils import tree_flatten

from . import tree

# dimension-like config keys a skeleton shrinks; structure keys (layer count, expert count, shard
# count, layer types) are left alone, because they decide the path set
_SHRINK = ("hidden_size", "intermediate_size", "moe_intermediate_size", "head_dim",
           "global_head_dim", "linear_key_head_dim", "linear_value_head_dim", "vocab_size",
           "embedding_length_per_layer_input", "num_attention_heads", "num_key_value_heads",
           "num_global_key_value_heads", "linear_num_key_heads", "linear_num_value_heads",
           "hc_count", "hc_lowrank", "indexer_n_heads", "indexer_head_dim", "heads_per_ngram")
# indexer_kv_heads is not shrunk: the QSA module asserts it is 1, and it is already minimal
# a vision-tower path: fed from the mmproj file (a GGUF) or the checkpoint's own tensors, never from
# the main tensor table this phase compares
_VISION_RE = re.compile(r"vision_tower|embed_vision|\.visual\.|patch_embed|\.merger|pos_embed"
                        r"|std_bias|std_scale|audio")


def _norm(path: str) -> str:
    """A tree path with any leading wrapper prefix removed. Some architectures' trees nest the text
    model under ``language_model.`` while the name map (and the loader's ``sanitize``) does not carry
    it, so the prefix is cosmetic for a placement comparison and is stripped from both sides."""
    return path[len("language_model."):] if path.startswith("language_model.") else path


def skeleton_paths(spec) -> set:
    """The parameter paths the architecture's tree has, built at skeleton scale."""
    cfg = copy.deepcopy(spec.config)

    def shrink(section):
        for key in _SHRINK:
            if key in section:
                section[key] = 8
    shrink(cfg)
    if isinstance(cfg.get("text_config"), dict):
        shrink(cfg["text_config"])
    if isinstance(cfg.get("vision_config"), dict):
        cfg["vision_config"] = {}                      # the tower's shape is irrelevant to paths
    _mod, _nested, model = tree.build(spec.model_type, cfg, spec.arch)
    return {path for path, _ in tree_flatten(model.parameters())}


def _landed(spec) -> set:
    """The tree paths the file's tensors feed: every landing, the slices of a stacked tensor, and
    the MTP block (the drafter owns those, so they count as fed here and are checked elsewhere)."""
    landed = set()
    for ref in spec.tensors.values():
        if ref.slices:
            landed |= {s.target for s in ref.slices}
        elif ref.target:
            landed.add(ref.target)
    for name in spec.mtp.names:
        ref = spec.tensors.get(name)
        if ref is not None and ref.target:
            landed.add(ref.target)
    return landed


def _ignored(path, spec, module) -> bool:
    """A path the reverse check does not hold the file to: the vision tower, an MTP layer beyond the
    decoder stack, or a buffer the arch names as config-backed."""
    if _VISION_RE.search(path):
        return True
    layers = spec._cfg("num_hidden_layers") or 0
    m = re.search(r"layers\.(\d+)\.", path)
    if m and int(m.group(1)) >= layers:
        return True                                    # an MTP layer's own modules
    return any(_norm(path).endswith(_norm(suffix))
               for suffix in getattr(module, "BACKED", ()))


def _facts(spec, module) -> set:
    """Tensor names that state a config value rather than a weight -- excluded from the forward
    check, and consumed by the config (the rope check below verifies the consumption)."""
    return {name for name in spec.tensors
            if any(name == suffix or name.endswith("." + suffix)
                   for suffix in getattr(module, "FACTS", ()))}


def _stack_gaps(spec) -> list:
    """A stacked tensor's slices must take exactly its rows on the cut axis: a ``split_rows`` that is
    only right at one shape leaves rows unaccounted for, and the loader would cut the wrong bytes."""
    gaps = []
    for name, ref in spec.tensors.items():
        if not ref.slices:
            continue
        axis = ref.slices[0].axis
        taken = sum(s.rows for s in ref.slices)
        have = ref.shape[axis]
        if taken != have:
            gaps.append(f"{name}: its slices take {taken} of {have} rows on axis {axis} -- fix "
                        f"split_rows in flow/formats/gguf/models/{spec.arch}.py")
    return gaps


def _rope_gap(spec, module) -> list:
    """A rope tensor the file states must agree with the config's rope. ``rope_freqs`` holds one
    factor per band -- 1.0 where the band rotates, a sentinel where it does not -- so the partial
    rotary factor is the share of active bands; a config that says 1.0 while the tensor says 0.25
    rotates bands the model never trained to rotate."""
    if not getattr(module, "ROPE_PARTIAL_FROM_TENSOR", False):
        return []
    ref = next((r for r in spec.tensors.values() if r.name.endswith("rope_freqs.weight")), None)
    if ref is None:
        return []
    from ..formats.gguf import header
    values = header.values(ref)
    factor = sum(1 for v in values if v == 1.0) / len(values)
    stated = ((spec.config.get("rope_parameters") or {}).get("full_attention") or {}).get(
        "partial_rotary_factor")
    if stated is None or abs(stated - factor) > 1e-6:
        return [f"rope_freqs.weight states partial_rotary_factor {factor:.4f}, the config says "
                f"{stated!r} -- full-attention rope would rotate bands the model did not train"]
    return []


def verify(spec) -> list:
    """The gaps this file's placement has, empty when every tensor lands, every module is fed, and
    every fact the file states is consumed. Nothing is loaded."""
    from ..formats.gguf import models as gguf_models
    if spec.format != "gguf":
        return []     # an MLX checkpoint is already in mlx-vlm's own spelling; mlx-vlm maps the
                      # names, so there is no file->tree landing for this phase to check
    module = gguf_models.get(spec.arch)
    if not spec.model_type or spec.gaps:
        return []                                      # the module could not be named: already a gap
    try:
        paths = skeleton_paths(spec)
    except Exception as e:
        return [f"the architecture's tree cannot be built at inspect ({type(e).__name__}: {e})"]

    landed = {_norm(p) for p in _landed(spec)}
    paths = {_norm(p) for p in paths}
    facts = _facts(spec, module)
    mtp = set(spec.mtp.names)
    vision = set(spec.vision.names)

    unmatched = sorted(_norm(ref.target) for ref in spec.tensors.values()
                       if ref.target and not ref.slices and ref.name not in mtp | facts | vision
                       and _norm(ref.target) not in paths)
    unfed = sorted(p for p in paths - landed if not _ignored(p, spec, module))

    arch_file = f"flow/formats/gguf/models/{spec.arch}.py"
    gaps = []
    if unmatched:
        gaps.append(f"{len(unmatched)} tensors match no module and would be dropped at load -- add "
                    f"a NAME_MAP entry in {arch_file} (the first is {unmatched[0]})")
    if unfed:
        gaps.append(f"{len(unfed)} modules receive no weights and would stay random -- the file has "
                    f"no tensor for them; check NAME_MAP coverage in {arch_file} (the first is "
                    f"{unfed[0]})")
    return gaps + _stack_gaps(spec) + _rope_gap(spec, module)