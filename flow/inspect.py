"""``inspect(model) -> ModelSpec``: dispatch to the format's plugin, then verify the spec against
mlx-vlm -- the module it would build and the tokenizer it would use. Nothing is loaded."""

import json
import re
from pathlib import Path

from mlx_vlm.utils import get_model_and_args

from .formats import plugin_for
from .settings import model_path
from .spec import ModelSpec
from .runtime import store

# what mlx-vlm raises when it cannot name a module for a config
ERRORS = (ValueError, KeyError, ImportError, NotImplementedError, TypeError, AttributeError)

# the architectures and formats tested end-to-end (tests/test_supported_models.py): HF model_type -> formats
SUPPORTED_MODELS = json.loads((Path(__file__).parent / "supported_models.json").read_text())

# a tensor name that spells a routed expert, in either spelling: what detection reads the config
# for, and what this checks the config actually stated
LOOSE_EXPERT_RE = re.compile(r"experts?\b|exps\b|switch_mlp|switch_glu")


def inspect(model) -> ModelSpec:
    path = model_path(model)
    plugin = plugin_for(path)
    spec = plugin.inspect(path)
    sizes(spec)
    verify_tokenizer(spec, plugin)
    verify_module(spec)
    verify_placement(spec)
    mark_supported(spec)
    return spec


def mark_supported(spec: ModelSpec) -> None:
    """Listed in ``supported_models.json`` (and the format matches): supported. Loadable but not
    listed: still allowed to load, with a note that the arch is untested."""
    spec.supported = not spec.gaps
    if spec.gaps:
        return
    if spec.format not in SUPPORTED_MODELS.get(spec.model_type, []):
        spec.notes.append(f"{spec.model_type}/{spec.format} is not in supported_models.json "
                          "-- loadable but untested")


def sizes(spec: ModelSpec) -> ModelSpec:
    """The streamable set and what is left when it is not in memory -- every number a run quotes
    comes from here. The planner names the candidates (``spec.plan_streams``, format-agnostic, MTP
    block excluded -- the drafter owns those tensors); the codec gate decides which the store can
    serve; the budget decides the rest at load."""
    candidates = spec.plan_streams()
    spec.stream_kinds = {n: k for n, k in candidates.items() if spec.stream_eligible(spec.tensors[n])}
    # what the plan found and the codec gate turned away: an MoE this way is still an MoE, and the
    # plan has to say its experts are resident rather than call the model dense
    spec.resident_kinds = {n: k for n, k in candidates.items() if n not in spec.stream_kinds}
    blocked = sorted({candidates[n] for n in candidates if n not in spec.stream_kinds})
    if blocked:
        spec.notes.append(f"{'/'.join(blocked)} tensors are resident: the checkpoint is not "
                          f"quantized, and the store serves codec bytes only")
    spec.streamed = sorted(spec.stream_kinds)
    spec.streamable_bytes = sum(spec.tensors[n].nbytes for n in spec.streamed)
    spec.resident_bytes = spec.on_disk_bytes - spec.streamable_bytes
    unstated = [n for n, ref in spec.tensors.items()
                if "expert" not in candidates.get(n, "") and LOOSE_EXPERT_RE.search(ref.name)]
    if unstated and not spec.summary()["experts"]:
        # detection reads the expert count off the config; an architecture whose file does not map
        # it would be planned dense, so say so rather than call an MoE dense in silence
        spec.notes.append(f"{len(unstated)} tensors look like experts, and the config states no "
                          f"expert count -- the model is planned dense")
    # an expert the store cannot group has no layer to land in, so nothing would ever resolve it.
    # A lookup table falls through the same way and is fine: its rows are the group.
    ungrouped = sorted(n for n in spec.streamed
                       if spec.stream_kinds[n] == "expert"
                       and store.group_of(spec.tensors[n].target)[3] not in store.PROJECTIONS)
    if ungrouped:
        spec.gaps.append(f"{len(ungrouped)} expert tensors have no group, so the store cannot "
                         f"serve them (the first is {ungrouped[0]})")
    return spec


def verify_tokenizer(spec: ModelSpec, plugin) -> None:
    try:
        spec.tokenizer = plugin.build_tokenizer(spec)
    except Exception as e:
        spec.gaps.append(f"tokenizer: {type(e).__name__}: {e}")


def verify_placement(spec: ModelSpec) -> None:
    """Would the file load into the tree it claims? Cross-checks the tensors against the tree's
    parameter paths (a skeleton build), the modules against the tensors, and the config against the
    facts the file states -- from the header alone. A gap here is a model that will not load
    correctly, so it is not supported."""
    from .runtime import placement
    spec.gaps += placement.verify(spec)


def verify_module(spec: ModelSpec) -> None:
    """Ask mlx-vlm twice for this config: which module it would build, and whether that module's
    config dataclass accepts what the file states. Both are its own answers. What the architecture's
    module says the canonical checkpoint would have named is tried first, then the config's own
    model_type."""
    if not spec.config:
        return                                  # the plugin already named the gap
    from .runtime import tree
    failure = None
    for model_type in dict.fromkeys(t for t in [spec.model_type, spec.config.get("model_type")] if t):
        try:
            _module, resolved = get_model_and_args(config={**spec.config, "model_type": model_type})
            tree.config_of(resolved, spec.config)
        except ERRORS as e:
            failure = f"mlx-vlm cannot build {model_type!r}: {type(e).__name__}: {e}"
            continue
        spec.model_type = resolved
        if resolved != model_type:
            spec.notes.append(f"mlx-vlm module: {model_type} -> {resolved}")
        return
    spec.gaps.append(failure)
