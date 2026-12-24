"""qwen4exp: the PLE + hyper-connection + QSA-indexer variant of qwen35.

transformers has no builder for it, so the config is flow's, built from the GGUF's own keys. The
name map is qwen35's plus what only this architecture has.

Reference:
https://github.com/iamwavecut/ninfer-all/blob/master/docs/maintainer/qwen4-exp-model.md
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

# HF config key -> GGUF metadata key
KEYS = {"hidden_size": "embedding_length",
        "num_attention_heads": "attention.head_count",
        "num_key_value_heads": "attention.head_count_kv",
        "head_dim": "attention.key_length",
        "rms_norm_eps": "attention.layer_norm_rms_epsilon",
        "max_position_embeddings": "context_length",
        "full_attention_interval": "full_attention_interval",
        "linear_conv_kernel_dim": "ssm.conv_kernel",
        "linear_key_head_dim": "ssm.state_size",
        "linear_num_key_heads": "ssm.group_count",
        "num_experts": "expert_count",
        "num_experts_per_tok": "expert_used_count",
        "moe_intermediate_size": "expert_feed_forward_length",
        "shared_expert_intermediate_size": "expert_shared_feed_forward_length",
        "hc_count": "hyper_connection.count",
        "hc_lowrank": "hyper_connection.low_rank",
        "indexer_n_heads": "attention.indexer.head_count",
        "indexer_head_dim": "attention.indexer.key_length",
        "indexer_budget": "attention.indexer.top_k",
        "ple_conv_kernel_size": "ple.conv_kernel",
        "ngram_size": "ple.ngram_size",
        "heads_per_ngram": "ple.heads_per_ngram"}


def _decoder_layers(m: dict, p: str) -> int:
    """block_count counts the MTP/nextn blocks too; the decoder stack is everything before them."""
    return m[f"{p}.block_count"] - m.get(f"{p}.nextn_predict_layers", 0)


# keys that need arithmetic, not a lookup
DERIVED = {
    "num_hidden_layers": _decoder_layers,
    # the only size an all-MoE checkpoint has for the dense FFN
    "intermediate_size": lambda m, p: m[f"{p}.expert_shared_feed_forward_length"],
    "linear_num_value_heads": lambda m, p: m[f"{p}.ssm.inner_size"] // m[f"{p}.ssm.state_size"],
    "linear_value_head_dim": lambda m, p: m[f"{p}.ssm.state_size"],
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


# qwen35's names, plus PLE, the hyper-connections (which replace every layer norm here) and the
# QSA indexer -- whose one fused Linear the checkpoint writes as two, q rows then k rows
NAME_MAP = qwen35moe.NAME_MAP | {
    ".ple_key.weight": ".ple.key_proj.weight",
    ".ple_value.weight": ".ple.value_proj.weight",
    ".ple_norm_key.weight": ".ple.norm_key.weight",
    ".ple_norm_query.weight": ".ple.norm_query.weight",
    ".ple_norm_conv.weight": ".ple.norm_conv.weight",
    ".ple_conv1d.weight": ".ple.conv1d.weight",
    ".hc_attn_down.weight": ".attn_hyper_connection.input_mix_weight_down.weight",
    ".hc_attn_up.weight": ".attn_hyper_connection.input_mix_weight_up.weight",
    ".hc_attn_inject.weight": ".attn_hyper_connection.block_inject_weight.weight",
    ".hc_attn_norm.weight": ".attn_hyper_connection.hc_norm.weight",
    ".hc_ffn_down.weight": ".mlp_hyper_connection.input_mix_weight_down.weight",
    ".hc_ffn_up.weight": ".mlp_hyper_connection.input_mix_weight_up.weight",
    ".hc_ffn_inject.weight": ".mlp_hyper_connection.block_inject_weight.weight",
    ".hc_ffn_norm.weight": ".mlp_hyper_connection.hc_norm.weight",
    ".indexer.q_norm.weight": ".self_attn.indexer.q_layernorm.weight",
    ".indexer.k_norm.weight": ".self_attn.indexer.k_layernorm.weight",
    ".indexer.q_proj.weight": ".self_attn.indexer.index_qk_proj.weight",
    ".indexer.k_proj.weight": ".self_attn.indexer.index_qk_proj.weight",
}

# the final hyper-connection mixer is the last op before the head -- there is no model.norm
CHECKPOINT_CLOSE = qwen35moe.CHECKPOINT_CLOSE

ROOT_MAP = qwen35moe.ROOT_MAP | {
    "output_hc_down.weight": "model.hyper_connection_mixer.input_mix_weight_down.weight",
    "output_hc_up.weight": "model.hyper_connection_mixer.input_mix_weight_up.weight",
    "output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight",
}

PREFIX = "language_model."

# llama.cpp writes every norm as 1 + w because transformers' classes are zero-centred, and
# mlx-vlm's are too, so the file's number has to come back down by one
OPS = {name: ("minus_one",) for name in [
    "output_hc_norm.weight", ".hc_attn_norm.weight", ".hc_ffn_norm.weight",
    ".attn_q_norm.weight", ".attn_k_norm.weight", ".indexer.q_norm.weight",
    ".indexer.k_norm.weight", ".ple_norm_key.weight", ".ple_norm_query.weight",
    ".ple_norm_conv.weight"]} | qwen35moe.OPS | {
    # the n-gram conv, in mlx's layout -- a view
    ".ple_conv1d.weight": ("reshape_last",)}

# the gated-delta projections are tiled the same way qwen35's are
REORDER = qwen35moe.REORDER

# the indexer's one fused Linear, which the file writes as two tensors -- the rows are joined in
# the order the module wants them, which is the converter's order, not the file's
FUSED = {".self_attn.indexer.index_qk_proj.weight":
         [".indexer.q_proj.weight", ".indexer.k_proj.weight"]}

# MTP: llama.cpp stores the nextn block as the layer after the decoder stack -- blk.{n}.* is the
# draft layer's own weights under the main table's names, blk.{n}.nextn.* its fusion and head. The
# drafter's parameters are the main tree's with the layer index zeroed; these are the exceptions.
# (llama.cpp src/models/qwen4exp.cpp: "[enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream", and the
# hc_head projections are the MTP head's final mixer, the nextn block's answer to output_hc_*.)
# (drafter path, the one op on the way, or None)
MTP_SPECIAL = {
    "nextn.enorm.weight": ("pre_fc_norm_embedding.weight", ("minus_one",)),
    "nextn.hnorm.weight": ("pre_fc_norm_hidden.weight", ("minus_one",)),
    "nextn.hc_head_norm.weight": ("hyper_connection_mixer.hc_norm.weight", ("minus_one",)),
    "nextn.hc_head_down.weight": ("hyper_connection_mixer.input_mix_weight_down.weight", None),
    "nextn.hc_head_up.weight": ("hyper_connection_mixer.input_mix_weight_up.weight", None),
}

# eh_proj is [fc_embedding | fc_hidden] fused along the input -- small enough to dequantize and
# split, which is what the drafter's two Linears want
MTP_SPLIT = {"nextn.eh_proj.weight": ("fc_embedding.weight", "fc_hidden.weight")}

# the reverse of FUSED: the production checkpoint stacks two tensors into one, so the file has fewer
# names than the tree has landings. Each slice is the tensor it was stacked from, so it lands -- and
# takes that name's ops, the gated-delta reorders included -- under it. The order inside a stack is
# the names' own, and matches the reference checkpoint row for row.
SPLIT = {".attn_qkv_gate.weight": [".attn_qkv.weight", ".attn_gate.weight"],
         ".ssm_beta_alpha.weight": [".ssm_beta.weight", ".ssm_alpha.weight"],
         ".hc_attn_down_inject.weight": [".hc_attn_down.weight", ".hc_attn_inject.weight"],
         ".hc_ffn_down_inject.weight": [".hc_ffn_down.weight", ".hc_ffn_inject.weight"]}


def shard_table(name, shape, metadata, config):
    """The PLE n-gram table: the file writes it as one flat tensor (its shards concatenated in index
    order), the tree splits it into ``split_ngram_parts`` row shards under the single PLE layer.
    Cut it into those shards the way mlx-vlm's ShardedEmbedding does -- divmod, the first
    ``remainder`` shards one row wider. ``None`` when this tensor is not the PLE table."""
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
    """How many rows of a stacked tensor one landing takes -- the landing's own row count, from the
    geometry the module builds it with."""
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
