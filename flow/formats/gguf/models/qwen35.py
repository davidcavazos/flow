"""qwen35: transformers builds its config, so this file is the name map -- gguf-py spells the
gated-delta block, the router and the stacked experts the way *transformers'* tree does, and
mlx-vlm's tree was written apart from that. Every row here is a name the two disagree on.
"""

# file suffix -> mlx-vlm module path, for the numbered per-layer tensors
NAME_MAP = {
    ".attn_q.weight": ".self_attn.q_proj.weight",
    ".attn_k.weight": ".self_attn.k_proj.weight",
    ".attn_v.weight": ".self_attn.v_proj.weight",
    ".attn_output.weight": ".self_attn.o_proj.weight",
    ".attn_q_norm.weight": ".self_attn.q_norm.weight",
    ".attn_k_norm.weight": ".self_attn.k_norm.weight",
    ".attn_norm.weight": ".input_layernorm.weight",
    ".post_attention_norm.weight": ".post_attention_layernorm.weight",
    # the gated-delta block
    ".attn_qkv.weight": ".linear_attn.in_proj_qkv.weight",
    ".attn_gate.weight": ".linear_attn.in_proj_z.weight",
    ".ssm_conv1d.weight": ".linear_attn.conv1d.weight",
    ".ssm_norm.weight": ".linear_attn.norm.weight",
    ".ssm_out.weight": ".linear_attn.out_proj.weight",
    ".ssm_alpha.weight": ".linear_attn.in_proj_a.weight",
    ".ssm_beta.weight": ".linear_attn.in_proj_b.weight",
    ".ssm_a": ".linear_attn.A_log",
    ".ssm_dt.bias": ".linear_attn.dt_bias",
    # the dense FFN
    ".ffn_gate.weight": ".mlp.gate_proj.weight",
    ".ffn_up.weight": ".mlp.up_proj.weight",
    ".ffn_down.weight": ".mlp.down_proj.weight",
    # the MoE block: the router, the stacked experts, the shared expert
    ".ffn_gate_inp.weight": ".mlp.gate.weight",
    ".ffn_gate_inp_shexp.weight": ".mlp.shared_expert_gate.weight",
    ".ffn_gate_exps.weight": ".mlp.switch_mlp.gate_proj.weight",
    ".ffn_up_exps.weight": ".mlp.switch_mlp.up_proj.weight",
    ".ffn_down_exps.weight": ".mlp.switch_mlp.down_proj.weight",
    ".ffn_gate_shexp.weight": ".mlp.shared_expert.gate_proj.weight",
    ".ffn_up_shexp.weight": ".mlp.shared_expert.up_proj.weight",
    ".ffn_down_shexp.weight": ".mlp.shared_expert.down_proj.weight",
}

# the unnumbered tensors
ROOT_MAP = {"token_embd.weight": "model.embed_tokens.weight",
            "output_norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight"}

# mlx-vlm's module is the wrapper (vision plus a nested text config), not the text config the
# GGUF builder names
MODEL_TYPE = "qwen3_5"

# mlx-vlm's tree wants every name under the text model's prefix
PREFIX = "language_model."

# layout ops the loader runs: the conv layout as a view, the gate stored as -exp(A_log), and the
# router of a 1-output Linear, stored flat
OPS = {".ssm_conv1d.weight": "reshape_last", ".ssm_a": "log_negate",
       ".ffn_gate_inp_shexp.weight": "reshape_row"}
