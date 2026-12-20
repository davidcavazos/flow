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

# mlx-vlm registers some MTP families under an architecture's experimental name while the
# checkpoints use the wrapper name -- qwen4_moe re-exports qwen4_exp, and the splitter and drafter
# are registered under qwen4_exp. Tried in order, once at load, when resolving MTP. This is a fact
# about mlx-vlm's registry, not about a file format, so both formats read it from here.
MODEL_TYPE_ALIASES = {"qwen4_moe": ("qwen4_exp",)}


def splitter_for(spec: ModelSpec):
    """mlx-vlm's MTP splitter for this spec's config, or None -- its own answer to "does this
    architecture have an MTP head"."""
    from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter

    config = spec.config or {}
    # mlx-vlm's own resolution first: the config's model_type, root or nested text
    splitter = get_mtp_splitter(source_config=config)
    if splitter is not None:
        return splitter
    # a production wrapper name is not a registry key -- retry under the architecture's aliases
    for alias in MODEL_TYPE_ALIASES.get(spec.model_type, ()):
        splitter = get_mtp_splitter(base_model_type=alias, source_config=config)
        if splitter is not None:
            return splitter
    return None


def target_config(spec: ModelSpec, options: dict):
    """The config to build the target model from. Normally the spec's own, but when a drafter will
    run and mlx-vlm only knows the architecture under an alias, the config declares the alias too:
    the drafter's compatibility check reads the built model's ``model_type`` and rejects the wrapper
    name. The spec keeps its canonical config -- only the target build sees the alias, and a run
    with MTP off builds exactly what it always did."""
    config = spec.config
    alias = next(iter(MODEL_TYPE_ALIASES.get(spec.model_type, ())), None)
    if alias is None or mode(options) == "off":
        return config

    def retype(value):
        # qwen4_moe -> qwen4_exp, qwen4_moe_text -> qwen4_exp_text; anything else is left alone
        return alias + value[len(spec.model_type):] \
            if isinstance(value, str) and value.startswith(spec.model_type) else value

    config = dict(config)
    config["model_type"] = retype(config.get("model_type"))
    text = config.get("text_config")
    if isinstance(text, dict):
        config["text_config"] = {**text, "model_type": retype(text.get("model_type"))}
    return config


def available(spec: ModelSpec) -> bool:
    """The file carries an MTP block and mlx-vlm knows how to draft with it."""
    return bool(spec.mtp.get("names")) and splitter_for(spec) is not None


def retargets(spec: ModelSpec, options: dict) -> bool:
    """Whether the target model must be built declaring an alias: a drafter will run (MTP on, or
    auto with an MTP block mlx-vlm can draft) and mlx-vlm only knows the architecture under an
    alias. The MLX loader uses this to route such a run through flow's tree build -- which applies
    :func:`target_config` -- instead of mlx-vlm's own loader, which reads the on-disk config and
    cannot take the alias."""
    return (mode(options) != "off" and spec.model_type in MODEL_TYPE_ALIASES
            and available(spec))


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
    ``auto`` is silent when the file has no MTP block, or when an expert cache would make drafting
    slow (the experts are not fully resident); ``on`` raises when it cannot be served."""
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
    if want == "auto":
        from . import stream
        if not stream.Pool(spec, settings).experts_resident:
            return None                        # an expert cache streams; MTP over it is slow
    from flow.formats import PLUGINS

    return PLUGINS[spec.format].mtp.load(spec, settings, arrays, codecs)