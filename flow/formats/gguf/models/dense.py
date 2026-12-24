"""The decoder-only rename skeleton: llama.cpp's leaf names to the tree's HF spellings, for the rows
every dense GGUF decoder shares. An architecture extends it with only what it adds -- a gated-delta
block, a router, expert stacks -- so the common rows live here once instead of in every table."""

DENSE_DECODER = {
    ".attn_q.weight": ".self_attn.q_proj.weight",
    ".attn_k.weight": ".self_attn.k_proj.weight",
    ".attn_v.weight": ".self_attn.v_proj.weight",
    ".attn_output.weight": ".self_attn.o_proj.weight",
    ".attn_q_norm.weight": ".self_attn.q_norm.weight",
    ".attn_k_norm.weight": ".self_attn.k_norm.weight",
    ".attn_norm.weight": ".input_layernorm.weight",
    ".post_attention_norm.weight": ".post_attention_layernorm.weight",
    ".ffn_gate.weight": ".mlp.gate_proj.weight",
    ".ffn_up.weight": ".mlp.up_proj.weight",
    ".ffn_down.weight": ".mlp.down_proj.weight",
}