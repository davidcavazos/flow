"""gemma4: the name map and the config the generic builder cannot derive.

The file writes the routed experts as one fused tensor per layer, ``ffn_gate_up_exps`` holding
gate and up stacked along the middle axis; the tree keeps them as two. ``SPLIT`` cuts it apart.
"""

from .dense import DENSE_DECODER

MODEL_TYPE = "gemma4"

# keys the file does not state, at the values gemma has always used: K and V are one projection,
# and the dense MLP is not double-wide
DEFAULTS = {"attention_k_eq_v": True, "use_double_wide_mlp": False}

# tensors that state a config value rather than a weight: the rope tensor is consumed by
# fix_config, never loaded as a parameter (placement.verify excludes it from the landing check)
FACTS = ("rope_freqs.weight",)
# the rope tensor's partial rotary factor must agree with the config (placement.verify checks it)
ROPE_PARTIAL_FROM_TENSOR = True

# the marker the template ends every turn with
CHECKPOINT_CLOSE = "<end_of_turn>"

# file suffix -> mlx-vlm module path, for the numbered per-layer tensors
NAME_MAP = {**DENSE_DECODER,
    ".pre_ffw_norm_2.weight": ".pre_feedforward_layernorm_2.weight",
    ".post_ffw_norm.weight": ".post_feedforward_layernorm.weight",
    ".post_ffw_norm_1.weight": ".post_feedforward_layernorm_1.weight",
    ".post_ffw_norm_2.weight": ".post_feedforward_layernorm_2.weight",
    ".ffn_norm.weight": ".pre_feedforward_layernorm.weight",
    ".ffn_gate_inp.weight": ".router.proj.weight",
    # the router's two scales, which the file writes beside the tensors they scale
    ".ffn_gate_inp.scale": ".router.scale",
    ".ffn_down_exps.scale": ".router.per_expert_scale",
    ".layer_output_scale.weight": ".layer_scalar",
    ".ffn_down_exps.weight": ".experts.switch_glu.down_proj.weight",
    # the two halves of the fused gate+up stack, which NAME_MAP resolves like any other suffix
    ".experts_gate.weight": ".experts.switch_glu.gate_proj.weight",
    ".experts_up.weight": ".experts.switch_glu.up_proj.weight",
}

# the tree keeps the text model under a wrapper prefix
PREFIX = "language_model."

ROOT_MAP = {"token_embd.weight": "model.embed_tokens.weight",
            "output_norm.weight": "model.norm.weight"}

# the fused gate+up stack: one file tensor, two landings, cut along the middle axis
SPLIT = {".ffn_gate_up_exps.weight": [".experts_gate.weight", ".experts_up.weight"]}


def _heads(metadata: dict, prefix: str, sliding: bool) -> int:
    """The key-head count of the first layer whose attention is ``sliding``."""
    counts = metadata[f"{prefix}.attention.head_count_kv"]
    pattern = metadata[f"{prefix}.attention.sliding_window_pattern"]
    return counts[next(i for i, s in enumerate(pattern) if s is sliding)]


def split_axis(suffix: str) -> int:
    return 1 if suffix in SPLIT else 0


def split_rows(suffix: str, config: dict) -> int:
    """One landing's share of the fused stack: half of it is the gate, half the up."""
    return config["moe_intermediate_size"]


def fix_config(config: dict, metadata: dict, spec) -> dict:
    """The partial rotary factor the metadata cannot state lives in the rope tensor: ``rope_freqs``
    holds one factor per band -- 1.0 where the band rotates, a sentinel where it does not -- and the
    share of active bands is the factor. Full attention uses proportional rope with it; the sliding
    layers use default rope and rotate every band."""
    from ..header import values
    ref = next((r for r in spec.tensors.values() if r.name.endswith("rope_freqs.weight")), None)
    if ref is None or ref.dtype != "float32":
        return config
    factors = values(ref)
    factor = sum(1 for v in factors if v == 1.0) / len(factors)
    full = (config.get("rope_parameters") or {}).get("full_attention")
    if isinstance(full, dict):
        full["partial_rotary_factor"] = factor
    return config


KEYS = {"num_kv_shared_layers": "attention.shared_kv_layers",
        "sliding_window": "attention.sliding_window",
        "final_logit_softcapping": "final_logit_softcapping",
        "num_experts": "expert_count",
        "top_k_experts": "expert_used_count",
        "moe_intermediate_size": "expert_feed_forward_length",
        "hidden_size_per_layer_input": "embedding_length_per_layer_input",
        }

# keys that need arithmetic: gemma4 alternates sliding and full attention, and the two have
# different head widths, key counts and rope bases
DERIVED = {
    # the key-head count is per layer, and follows the attention pattern: the sliding layers' and
    # the full-attention layers' are read off the first layer of each kind
    "num_key_value_heads": lambda m, p: _heads(m, p, True),
    "num_global_key_value_heads": lambda m, p: _heads(m, p, False),
    "enable_moe_block": lambda m, p: bool(m.get(f"{p}.expert_count")),
    "head_dim": lambda m, p: m[f"{p}.attention.key_length_swa"],
    "global_head_dim": lambda m, p: m[f"{p}.attention.key_length"],
    "layer_types": lambda m, p: ["sliding_attention" if s else "full_attention"
                                 for s in m[f"{p}.attention.sliding_window_pattern"]],
    "rope_parameters": lambda m, p: {
        "full_attention": {"rope_theta": m[f"{p}.rope.freq_base"], "rope_type": "proportional",
                           "partial_rotary_factor": 1.0},
        "sliding_attention": {"rope_theta": m[f"{p}.rope.freq_base_swa"], "rope_type": "default",
                              "partial_rotary_factor": 1.0}},
}