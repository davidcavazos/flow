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
OPS = {".ssm_conv1d.weight": ("reshape_last",), ".ssm_a": ("log_negate",),
       ".ffn_gate_inp_shexp.weight": ("reshape_row",)}

# The v-side reorder: the converter stores the gated-delta projections with the v-side rows tiled
# per head group and the tree wants them grouped, the [q | k] prefix rows left where they are. It
# is a permutation, so it changes nothing -- but *where* it runs depends on the axis: on a
# quantized tensor a row is a whole quant block (the row axis is free) while a column is one
# element of a block (the packed axis is not), and on the packed axis it runs in the leaf, on the
# activation. (axis, head_dim, prefix rows); "2kd" = 2 * key_head_dim * num_key_heads.
REORDER = {".attn_gate.weight": (0, 128, 0), ".ssm_alpha.weight": (0, 1, 0),
           ".ssm_beta.weight": (0, 1, 0), ".ssm_a": (0, 1, 0),
           ".ssm_dt.bias": (0, 1, 0), ".ssm_out.weight": (1, 128, 0),
           ".attn_qkv.weight": (0, 128, "2kd"), ".ssm_conv1d.weight": (0, 128, "2kd")}

# MTP: llama.cpp stores the nextn block as blk.{n}.* -- the draft layer's own weights under the
# main table's names -- plus blk.{n}.nextn.* for its fusion and head. The drafter's parameters are
# the main tree's with the layer index zeroed. qwen3.5's MTP head is a single fused fc over
# [enorm(e); hnorm(h)] and a final norm before the shared head (llama.cpp qwen35.cpp); no
# hyper-connections, so no hc_head. The drafter's RMSNorms are plain (mlx.nn), as is the main
# model's, and the file's norms are already the effective weight -- no op, unlike qwen4exp's
# zero-centered norm, which is why this table carries none.
MTP_SPECIAL = {
    "nextn.enorm.weight": ("pre_fc_norm_embedding.weight", None),
    "nextn.hnorm.weight": ("pre_fc_norm_hidden.weight", None),
    "nextn.shared_head_norm.weight": ("norm.weight", None),
}

# the fused input projection, dequantized and cut along the input -- one target here (a single fc),
# two for qwen4exp's hyper-connection head
MTP_SPLIT = {"nextn.eh_proj.weight": ("fc.weight",)}

# what the store may take instead of keeping resident, and which budget it answers to
STREAMED = {"_exps.weight": "expert", "per_layer_token_embd.weight": "ngram"}
