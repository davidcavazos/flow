"""qwen35moe: the same tree, names and gated-delta config as qwen35, under its own mlx-vlm module,
plus the expert block the file states and only an MoE checkpoint has."""

from . import qwen35

MODEL_TYPE = "qwen3_5_moe"

NAME_MAP = qwen35.NAME_MAP
ROOT_MAP = qwen35.ROOT_MAP
PREFIX = qwen35.PREFIX
OPS = qwen35.OPS
REORDER = qwen35.REORDER
SPLIT = qwen35.SPLIT
split_rows = qwen35.split_rows

# what the store may take instead of keeping resident, and which budget it answers to
STREAMED = {"_exps.weight": "expert"}

# the MTP block is the same nextn structure as the dense model, MoE or not
MTP_SPECIAL = qwen35.MTP_SPECIAL
MTP_SPLIT = qwen35.MTP_SPLIT

# qwen35's gated-delta keys, plus the expert block
KEYS = qwen35.KEYS | {"moe_intermediate_size": "expert_feed_forward_length",
                      "shared_expert_intermediate_size": "expert_shared_feed_forward_length",
                      "num_experts": "expert_count",
                      "num_experts_per_tok": "expert_used_count"}

# qwen35's derivations, plus the dense FFN width: an all-expert file has no feed_forward_length, and
# the shared expert is the only dense width it states
DERIVED = qwen35.DERIVED | {
    "intermediate_size": lambda m, p: m[f"{p}.expert_shared_feed_forward_length"]}