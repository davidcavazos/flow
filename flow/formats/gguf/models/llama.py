"""llama: transformers' builder for this arch needs torch, so the config is flow's, and the name
map is the HF spellings mlx-vlm's tree wants. Both are straight lookups."""

# HF config key -> GGUF metadata key
KEYS = {"vocab_size": "tokenizer.ggml.tokens",          # a length: arrays are counts
        "hidden_size": "llama.embedding_length",
        "num_hidden_layers": "llama.block_count",
        "num_attention_heads": "llama.attention.head_count",
        "num_key_value_heads": "llama.attention.head_count_kv",
        "head_dim": "llama.attention.key_length",
        "intermediate_size": "llama.feed_forward_length",
        "max_position_embeddings": "llama.context_length",
        "rms_norm_eps": "llama.attention.layer_norm_epsilon",
        "bos_token_id": "tokenizer.ggml.bos_token_id",
        "eos_token_id": "tokenizer.ggml.eos_token_id",
        "pad_token_id": "tokenizer.ggml.padding_token_id"}

DEFAULTS = {"model_type": "llama", "hidden_act": "silu", "rms_norm_eps": 1e-6}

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

ROOT_MAP = {"token_embd.weight": "model.embed_tokens.weight",
            "output_norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight"}


def build_config(metadata: dict, names: tuple) -> dict:
    config = {key: metadata[gguf] for key, gguf in KEYS.items() if gguf in metadata}
    # older files spell the head counts without the ``attention.`` level
    for key, old in (("num_attention_heads", "llama.head_count"),
                     ("num_key_value_heads", "llama.head_count_kv")):
        if key not in config and old in metadata:
            config[key] = metadata[old]
    config.update(DEFAULTS)
    # files without an explicit key_length: the head is hidden / heads
    if "head_dim" not in config and config.get("num_attention_heads"):
        config["head_dim"] = config["hidden_size"] // config["num_attention_heads"]
    theta = metadata.get("llama.rope.freq_base")
    if theta:
        config["rope_parameters"] = {"rope_type": "default", "rope_theta": theta}
    config["tie_word_embeddings"] = "output.weight" not in names
    return config
