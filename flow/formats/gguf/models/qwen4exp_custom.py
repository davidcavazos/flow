"""qwen4exp custom rules -- the flow-side facts the generator cannot derive.

The JSON (qwen4exp.json, from `flow generate-gguf-arch`) carries the derived rules, including
BACKED, CONFIG_OVERRIDES, CHECKPOINT_CLOSE, MTP_SPLIT, and SHARD_TABLE. This module carries the
remaining config arithmetic (DERIVED) and defaults.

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

# keys the GGUF cannot state, at HF's own defaults (mlx-vlm's dataclass requires them)
DEFAULTS = {"output_gate_type": "sigmoid", "split_ngram_parts": 128, "indexer_kv_heads": 1,
            "rope_parameters": {"rope_type": "default"}}

# ops the generator cannot derive from the trace. The shared-expert gate is a 1-output Linear;
# the real converter stores it flat (N,), which reshape_row lifts back to (1, N). The generator's
# synthetic checkpoint (the master converter) stores it (1, N), so the trace shows no such tensor
# and the rule is curation about the real file, not converter behaviour. Merged row-wise onto the
# generated OPS by models.get (a custom row extends the table, it does not replace it).
OPS = {".ffn_gate_inp_shexp.weight": ("reshape_row",)}

# Remaining keys need flow-specific composition; converter-derivable keys are in the JSON.
DERIVED = {
    # the only size an all-MoE checkpoint has for the dense FFN
    "intermediate_size": lambda m, p: m[f"{p}.expert_shared_feed_forward_length"],
    "ngram_vocab_size_base": lambda m, p: min(m[f"{p}.ple.head_vocab_sizes"]) - 1,
    "ple_embed_dim": lambda m, p: m[f"{p}.embedding_length_per_layer_input"] \
        * m[f"{p}.ple.heads_per_ngram"] * (m[f"{p}.ple.ngram_size"] - 1),
    "indexer_compress_ratio": lambda m, p: next((c for c in m[f"{p}.attention.compress_ratios"]
                                                 if c), 4),
}
