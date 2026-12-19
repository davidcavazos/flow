"""llama: the name map is the HF spellings mlx-vlm's tree wants; the config is the generic shape
the builder derives for any architecture, plus what only llama's files need."""

# what the file cannot state, at the values llama has always used
DEFAULTS = {"hidden_act": "silu", "rms_norm_eps": 1e-6}

# llama 3's turn end; llama 2's is "</s>", which no file flow serves states
CHECKPOINT_CLOSE = "<|eot_id|>"

# file name -> mlx-vlm tree path
NAME_MAP = {".attn_q.weight": ".self_attn.q_proj.weight",
            ".attn_k.weight": ".self_attn.k_proj.weight",
            ".attn_v.weight": ".self_attn.v_proj.weight",
            ".attn_output.weight": ".self_attn.o_proj.weight",
            ".attn_q_norm.weight": ".self_attn.q_norm.weight",
            ".attn_k_norm.weight": ".self_attn.k_norm.weight",
            ".attn_norm.weight": ".input_layernorm.weight",
            ".ffn_gate.weight": ".mlp.gate_proj.weight",
            ".ffn_up.weight": ".mlp.up_proj.weight",
            ".ffn_down.weight": ".mlp.down_proj.weight",
            ".ffn_norm.weight": ".post_attention_layernorm.weight"}

# the converter interleaves each head's Q and K rows for its rope kernel (conversion/llama.py,
# LlamaModel.permute); the tree wants HF's order. Q is split by head count, K by key-head count.
SWAP = {".attn_q.weight": "num_attention_heads", ".attn_k.weight": "num_key_value_heads"}

ROOT_MAP = {"token_embd.weight": "model.embed_tokens.weight",
            "output_norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight"}


def fix_config(config: dict, metadata: dict, names: tuple) -> dict:
    # older files spell the head counts without the ``attention.`` level
    for key, old in (("num_attention_heads", "llama.head_count"),
                     ("num_key_value_heads", "llama.head_count_kv")):
        if key not in config and old in metadata:
            config[key] = metadata[old]
    # files without an explicit key_length: the head is hidden / heads
    if "head_dim" not in config and config.get("num_attention_heads"):
        config["head_dim"] = config["hidden_size"] // config["num_attention_heads"]
    theta = metadata.get("llama.rope.freq_base")
    if theta:
        # mlx-vlm's LlamaConfig reads rope_theta and rope_scaling, not a rope_parameters block
        config["rope_theta"] = theta
        config["rope_parameters"] = {"rope_type": "default", "rope_theta": theta}
    # llama.cpp keeps a llama3 rope scaling only as a rope_freqs tensor, at its own defaults
    if any(n.endswith("rope_freqs.weight") for n in names):
        config["rope_scaling"] = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                  "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}
    return config