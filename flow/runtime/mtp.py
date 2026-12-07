"""MTP speculative decoding: the checkpoint's own nextn block as a drafter.

mlx-vlm's speculative loop takes the drafter as a module (``draft_model``) and verifies every draft
token with the target, so greedy output is identical with MTP on or off -- the drafter only buys
speed. Recognition is mlx-vlm's too: ``get_mtp_splitter`` answers whether the architecture has an MTP
head and how to build it, and the drafter class comes from the same registry. What differs per format
is where the nextn block's bytes come from -- the plugin's ``mtp`` module fills a built drafter from
the file (GGUF) or loads one off disk (MLX, through mlx-vlm's own splitter).

The flag, ``--mtp auto|on|off|FILE``: ``auto`` is on when the model file carries an MTP block and
the run fits its budget (the MTP bytes count as resident, so the run guard already weighs them),
``on`` demands it, ``off`` is off, and a path loads the drafter from a separate file -- a standalone
drafter checkpoint or a native checkpoint with MTP tensors.
"""

import mlx_vlm

from flow.settings import Settings
from flow.spec import ModelSpec

KIND = "mtp"


def splitter_for(spec: ModelSpec):
    """mlx-vlm's MTP splitter for this spec's config, or None -- its own answer to "does this
    architecture have an MTP head"."""
    from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter

    return get_mtp_splitter(source_config=spec.config or {})


def available(spec: ModelSpec) -> bool:
    """The file carries an MTP block and mlx-vlm knows how to draft with it."""
    return bool(spec.mtp.get("names")) and splitter_for(spec) is not None


def build(spec: ModelSpec):
    """An empty drafter module, built the way mlx-vlm's splitter builds one: the registry's config
    and class, the block size the checkpoint's depth says."""
    from mlx_vlm.utils import get_model_and_args

    splitter = splitter_for(spec)
    if splitter is None:
        return None
    text_config = splitter.read_text_config(spec.config)
    draft_config = {"model_type": splitter.output_model_type, "text_config": text_config,
                    "block_size": splitter.depth(text_config) + splitter.block_size_extra,
                    "tie_word_embeddings": bool(
                        text_config.get("tie_word_embeddings",
                                        splitter.tie_word_embeddings_default))}
    draft_config.update(splitter.extra_config(text_config))
    arch, _ = get_model_and_args(draft_config)
    return arch.Model(arch.ModelConfig.from_dict(draft_config))


def kind_for(spec: ModelSpec) -> str:
    from mlx_vlm.speculative.drafters import DRAFTER_KIND_BY_MODEL_TYPE

    splitter = splitter_for(spec)
    return DRAFTER_KIND_BY_MODEL_TYPE.get(splitter.output_model_type, KIND) \
        if splitter else KIND


def from_file(path: str):
    """``(drafter, kind)`` from a separate MTP file -- mlx-vlm's own drafter loader, which auto-
    detects the kind from the drafter's config."""
    from mlx_vlm.speculative.drafters import load_drafter

    return load_drafter(path)


def mode(settings: dict) -> str:
    """The ``--mtp`` setting: off, auto, on, or a path."""
    return str(settings.get("mtp") or Settings().mtp).strip().lower()


def load(spec: ModelSpec, settings: dict, arrays=None, codecs=None):
    """``(drafter, kind, keep)`` or None -- what the flag asks for, loaded by the spec's format.
    ``auto`` is silent when the file has no MTP block; ``on`` raises when it cannot be served."""
    want = mode(settings)
    if want == "off":
        return None
    if want not in ("auto", "on"):
        drafter, kind = from_file(want)        # a separate MTP file
        return drafter, kind, None
    if not available(spec):
        if want == "on":
            raise ValueError(f"{spec.path}: no MTP block in the file, or mlx-vlm has no drafter "
                             f"for {spec.model_type!r}")
        return None
    from flow.formats import PLUGINS

    return PLUGINS[spec.format].mtp.load(spec, settings, arrays, codecs)