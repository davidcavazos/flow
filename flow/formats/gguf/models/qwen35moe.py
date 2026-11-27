"""qwen35moe: the same tree and the same names as qwen35, under its own mlx-vlm module."""

from . import qwen35

NAME_MAP = qwen35.NAME_MAP
ROOT_MAP = qwen35.ROOT_MAP
PREFIX = qwen35.PREFIX
OPS = qwen35.OPS
REORDER = qwen35.REORDER
MODEL_TYPE = "qwen3_5_moe"
STREAMED = qwen35.STREAMED
