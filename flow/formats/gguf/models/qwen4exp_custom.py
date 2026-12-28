"""qwen4exp custom rules -- the flow-side facts the generator cannot derive.

The JSON (qwen4exp.json, from `flow generate-gguf-arch`) carries the derived rules: NAME_MAP,
ROOT_MAP, OPS, KEYS, SPLIT, FUSED, REORDER. This module carries what the trace cannot state: the
config arithmetic (DERIVED), the defaults mlx-vlm's dataclass requires, the PLE shard table, the
MTP drafter's mapping, and the checkpoint marker.

The NAME_MAP targets are the tree's own spellings, not HF's. mlx-vlm's ``sanitize`` does NOT do the
expert hop for these keys: it renames ``model.language_model.layers.N.mlp.experts.*`` (the HF
checkpoint's spelling), but flow's names carry the ``language_model.`` wrapper prefix
(``language_model.model.layers.N.*``), which sanitize's expert block never matches. So the generator
emits the routed experts straight onto the tree's ``switch_mlp.{gate,up,down}_proj.weight`` (the
spelling the store's expert regexes and the tree's leaves both key on), and this module does not
re-state them. The MTP block is the one place sanitize's domain differs: flow hands the nextn
tensors to the drafter's own tree (flow.runtime.mtp); MTP_SPECIAL is derived into the JSON, and
MTP_SPLIT below carries the one fused projection the trace cannot name.
"""

from . import qwen35moe

ARCH = "qwen4exp"
MODEL_TYPE = "qwen4_moe"

# module paths the file does not feed: the PLE embedding's per-head bookkeeping is config-backed
# (the metadata states ple.layer_multipliers / head_offsets / head_vocab_sizes), not a weight
BACKED = ("ple.ple_embedding.layer_multipliers",
          "ple.ple_embedding.ngram_heads_offsets",
          "ple.ple_embedding.ngram_heads_vocab_sizes")

# keys the GGUF cannot state, at HF's own defaults (mlx-vlm's dataclass requires them)
DEFAULTS = {"output_gate_type": "sigmoid", "split_ngram_parts": 128, "indexer_kv_heads": 1,
            "rope_parameters": {"rope_type": "default"}}

# a prefix the tree wants on every name (the text model lives under a wrapper)
PREFIX = "language_model."

# ops the generator cannot derive from the trace. The shared-expert gate is a 1-output Linear;
# the real converter stores it flat (N,), which reshape_row lifts back to (1, N). The generator's
# synthetic checkpoint (the master converter) stores it (1, N), so the trace shows no such tensor
# and the rule is curation about the real file, not converter behaviour. Merged row-wise onto the
# generated OPS by models.get (a custom row extends the table, it does not replace it).
OPS = {".ffn_gate_inp_shexp.weight": ("reshape_row",)}

# the final hyper-connection mixer is the last op before the head -- there is no model.norm
CHECKPOINT_CLOSE = qwen35moe.CHECKPOINT_CLOSE


def _decoder_layers(m: dict, p: str) -> int:
    """block_count counts the MTP/nextn blocks too; the decoder stack is everything before them."""
    return m[f"{p}.block_count"] - m.get(f"{p}.nextn_predict_layers", 0)


# keys that need arithmetic, not a lookup. num_hidden_layers and linear_num_value_heads are not
# here: the generic builder already derives them (block_count minus nextn; ssm.time_step_rank is a
# KEYS lookup), and a DERIVED row would only shadow them with a formula that happens to agree on
# this arch (vhd == khd) but is not general.
DERIVED = {
    # the only size an all-MoE checkpoint has for the dense FFN
    "intermediate_size": lambda m, p: m[f"{p}.expert_shared_feed_forward_length"],
    "linear_value_head_dim": lambda m, p: m[f"{p}.ssm.inner_size"] // m[f"{p}.ssm.time_step_rank"],
    # llama.cpp numbers the PLE layers from zero, mlx-vlm from one
    "ple_layer_ids": lambda m, p: [int(x) + 1 for x in m[f"{p}.ple.layers"]],
    "ngram_vocab_size_base": lambda m, p: min(m[f"{p}.ple.head_vocab_sizes"]) - 1,
    "layer_types": lambda m, p: ["linear_attention" if r else "full_attention"
                                 for r in m[f"{p}.attention.recurrent_layers"]
                                 [:_decoder_layers(m, p)]],
    "ple_embed_dim": lambda m, p: m[f"{p}.embedding_length_per_layer_input"] \
        * m[f"{p}.ple.heads_per_ngram"] * (m[f"{p}.ple.ngram_size"] - 1),
    "indexer_compress_ratio": lambda m, p: next((c for c in m[f"{p}.attention.compress_ratios"]
                                                 if c), 4),
    "rope_parameters": lambda m, p: {
        "rope_type": "default", "rope_theta": m[f"{p}.rope.freq_base"],
        "mrope_section": [s for s in m[f"{p}.rope.dimension_sections"] if s],
        "partial_rotary_factor": m[f"{p}.rope.dimension_count"] / m[f"{p}.attention.key_length"]},
}


def fix_config(config: dict, metadata: dict, spec) -> dict:
    # the model's eos, not the tokenizer's: the n-gram layer hashes it (it is the context fill value)
    ple_eos = metadata.get(f"{ARCH}.ple.eos_token_id")
    if ple_eos:
        config["eos_token_id"] = ple_eos
    return config


# MTP: llama.cpp stores the nextn block as the layer after the decoder stack. MTP_SPECIAL (the
# drafter-path exceptions) is DERIVED into the JSON by the generator -- it inverts the trace's
# filter+rename chain to recover the canonical HF head name per nextn tensor. What stays here is
# MTP_SPLIT: eh_proj is [fc_embedding | fc_hidden] fused along the input (a cat whose operands the
# trace records without names), and the drafter's two Linears want it split -- not derivable.
MTP_SPLIT = {"nextn.eh_proj.weight": ("fc_embedding.weight", "fc_hidden.weight")}


def shard_table(name, shape, metadata, config):
    """The PLE n-gram table: the file writes it as one flat tensor, the tree splits it into
    ``split_ngram_parts`` row shards. ``None`` when this tensor is not the PLE table."""
    if name != "per_layer_token_embd.weight" or shape is None:
        return None
    layers = metadata.get(f"{ARCH}.ple.layers") or []
    if not layers:
        return None
    layer, parts = int(layers[0]), config["split_ngram_parts"]
    base, rem = divmod(int(shape[0]), parts)
    return [(f"model.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.{j}.weight",
             base + (1 if j < rem else 0)) for j in range(parts)]


def split_rows(suffix: str, config: dict) -> int:
    """How many rows of a stacked tensor one landing takes -- the landing's own row count."""
    key = config["linear_key_head_dim"] * config["linear_num_key_heads"]
    value = config["linear_value_head_dim"] * config["linear_num_value_heads"]
    heads = config["linear_num_value_heads"]
    return {".attn_qkv.weight": 2 * key + value,          # q | k | v
            ".attn_gate.weight": value,                   # the output gate
            ".ssm_beta.weight": heads, ".ssm_alpha.weight": heads,
            ".hc_attn_down.weight": config["hc_lowrank"],
            ".hc_ffn_down.weight": config["hc_lowrank"],
            ".hc_attn_inject.weight": config["hc_count"],
            ".hc_ffn_inject.weight": config["hc_count"]}[suffix]