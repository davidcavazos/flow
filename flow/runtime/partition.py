"""The streaming plan: which names the stores serve, and how -- one definition, asked by the expert
store and the n-gram store alike, so the two cannot be planned apart.

Two layers, one per question:

* :func:`detect` -- what the model *could* stream, format-agnostically, off the canonical names
  (``TensorRef.target``, the tree path both formats resolve to) and the config. This is the
  planner's answer; ``ModelSpec.plan_streams`` is the surface.
* the store's grouping (``group_of``) and mlx-vlm's own ``moe_offload.plan`` -- what the stores
  can *serve*: the strict regexes over the names the file actually wrote. A candidate the store
  cannot group never reaches a budget (the codec gate, ``ModelSpec.stream_eligible``, keeps it
  resident first anyway).

The n-gram rule is the shape mlx-vlm gives a table too big to join: a sharded embedding's tensors
are its row shards, and the store serves each of them the whole table's rows -- the leaf adds its
shard's offset. Everything else is resident.
"""

import re

from mlx_vlm import moe_offload

# a sharded embedding's tensor: mlx-vlm splits a table too big to join (the n-gram table) into
# checkpoint-sized row shards, so the store can serve the table a shard at a time
SHARDS_RE = re.compile(r"^(?P<container>.+)\.shards\.(?P<j>\d+)\.weight$")

# a routed expert's tensor: a layer's MoE block -- stacked, fused, or per-expert -- shared experts
# excluded (they are resident). Deliberately looser than mlx-vlm's own regexes: detection names
# what the model could stream; the store's grouping is the strict one, and a candidate the store
# cannot group is caught by the codec gate before it ever reaches a budget.
EXPERT_RE = re.compile(r"layers\.\d+\..*(?:experts|switch_mlp)\b")

# the n-gram table's row shards, as the files write them: mlx-vlm's ShardedEmbedding spelling
# ``<container>.shards.<j>.<kind>`` (production checkpoints, and the GGUF slices) or the
# tiny-random checkpoints' ``<container>.shard_<j>.<kind>``
NGRAM_RE = re.compile(r"\.ngram_embedding\.shards?[\._]\d+\.")

# one shard's tensor, the way the store groups it: the container, the shard, and the kind
NGRAM_SHARD_RE = re.compile(
    r"^(?P<container>.+\.ngram_embedding)\.shards\.(?P<j>\d+)\.(?P<kind>weight|scales|biases)$")


def _states(spec, key) -> bool:
    """Whether the config states the key, top level or inside ``text_config`` -- list values
    included, which ``ModelSpec._cfg`` skips because they are not numbers."""
    if key in spec.config:
        return True
    nested = spec.config.get("text_config")
    return isinstance(nested, dict) and key in nested


def detect(spec) -> dict:
    """``{tensor name: kind}`` for every expert/ngram tensor the model has -- the format-agnostic
    streaming plan. Detection runs on the canonical names (``TensorRef.target``, with the GGUF
    flat table's shard slices standing in for it) and the config: a model only has experts if it
    states them (``num_experts``), only an n-gram table if it states PLE (``ple_layer_ids``).
    The result is keyed by the file's own names -- where the store looks up the bytes.

    Codec eligibility is a separate gate (``ModelSpec.stream_eligible``): a native-dtype tensor
    is a candidate, but the store serves codec bytes, so it stays resident."""
    has_experts = (spec._cfg("num_experts") or 0) > 1
    has_ngram = _states(spec, "ple_layer_ids")
    mtp = set(spec.mtp.get("names", ()))       # the drafter owns those tensors; they stream nowhere
    kinds: dict = {}
    for name, ref in spec.tensors.items():
        if name in mtp:
            continue
        if ref.slices:
            continue                        # a stacked tensor: its slices are the tensors
        targets = [ref.target or ref.name]
        if has_experts and any(EXPERT_RE.search(t) and "shared_expert" not in t for t in targets):
            kinds[name] = "expert"
        elif has_ngram and any(NGRAM_RE.search(t) for t in targets):
            kinds[name] = "ngram"
    return kinds


def plan(names) -> dict:
    """The whole plan in one pass: mlx-vlm's expert partition, plus ``"shards"`` -- the n-gram
    table's sharded leaves, ``{container: [leaf paths]}`` in shard order."""
    out = moe_offload.plan(names)
    out["shards"] = shards(names)
    return out


def shards(names) -> dict:
    """``{container: [tensor names]}`` -- the sharded embeddings' tensors, in shard order."""
    found: dict = {}
    for name in names:
        m = SHARDS_RE.match(name)
        if m:
            found.setdefault(m["container"], []).append((int(m["j"]), name))
    return {c: [n for _j, n in sorted(v)] for c, v in found.items()}