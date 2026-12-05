"""The streaming plan: which names the stores serve, and how -- one definition, asked by the expert
store and the n-gram store alike, so the two cannot be planned apart.

The expert rules are mlx-vlm's own regexes (``moe_offload``'s): a name that names a routed expert's
tensor, per-expert or stacked, is an expert. The n-gram rule is the shape mlx-vlm gives a table too
big to join: a sharded embedding's tensors are its row shards, ``<container>.shards.<j>.weight``,
and the store serves each of them the whole table's rows -- the leaf adds its shard's offset.
Everything else is resident. Names are tensor names, the way ``moe_offload.plan`` takes them.
"""

import re

from mlx_vlm import moe_offload

# a sharded embedding's tensor: mlx-vlm splits a table too big to join (the n-gram table) into
# checkpoint-sized row shards, so the store can serve the table a shard at a time
SHARDS_RE = re.compile(r"^(?P<container>.+)\.shards\.(?P<j>\d+)\.weight$")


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