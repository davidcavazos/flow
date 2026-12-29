"""qwen4exp custom rules -- the flow-side facts the generator cannot derive.

The JSON (qwen4exp.json, from `flow generate-gguf-arch`) carries the derived rules, including
BACKED, CONFIG_OVERRIDES, CHECKPOINT_CLOSE, MTP_SPLIT, SHARD_TABLE, and the validated composed
DERIVED rules. This module retains only defaults that are checkpoint-specific rather than
invariant across checkpoints.

The NAME_MAP targets are the tree's own spellings, not HF's. mlx-vlm's ``sanitize`` does NOT do the
expert hop for these keys: it renames ``model.language_model.layers.N.mlp.experts.*`` (the HF
checkpoint's spelling), but flow's names carry the ``language_model.`` wrapper prefix
(``language_model.model.layers.N.*``), which sanitize's expert block never matches. So the generator
emits the routed experts straight onto the tree's ``switch_mlp.{gate,up,down}_proj.weight`` (the
spelling the store's expert regexes and the tree's leaves both key on), and this module does not
re-state them. The MTP block is the one place sanitize's domain differs: flow hands the nextn
tensors to the drafter's own tree (flow.runtime.mtp); MTP_SPECIAL and MTP_SPLIT are derived into
the JSON.
"""

# These values are not safe to infer from a synthetic checkpoint or a dataclass default.
# indexer_kv_heads is tree-validated and is emitted in the JSON instead.
DEFAULTS = {"output_gate_type": "sigmoid", "split_ngram_parts": 128,
            "rope_parameters": {"rope_type": "default"}}
