"""Rotary embedding styles, chosen per architecture.

Which pairing a checkpoint uses is an architecture property, not a model
detail: mlx's RoPE offers ``half`` (pairs ``(x[i], x[i+dim/2])``, the HF default)
and ``interleaved`` (adjacent pairs), and llama.cpp picks per arch - llama and
qwen3next get ``half``, the qwen35/qwen35moe family gets the interleaved
(MRoPE) table. mlx-lm's model code always builds the half one, which is wrong
for those architectures.

Adding a style (yarn, mrope, ...) means adding a factory here and a line in
``DEFAULTS``; models only ever call :func:`build` with a style name, and
``flow.load(..., rope=...)`` overrides the default from the CLI.

What is settled and what is not. The grouping in the delta-net layers *is*
empirical: at 4B (32 value heads, 16 key heads) tiling the key heads is coherent
and ``repeat_interleave`` - what mlx-lm, mlx-vlm and HF do - is gibberish, so
``mx.tile`` stays. The rope style is not: no test in this repo tells the two
apart (at 0.8B both answer "Paris", at 4B both are coherent, and grouping is a
no-op at 0.8B, so the 2x2 matrix has no discriminating cell). The ``DEFAULTS``
line for the qwen35 family is a policy call taken from llama.cpp's per-arch rope
table, which mlx-vlm also follows; ``half`` is what mlx-lm hardcodes and what the
reference outputs were produced under. Keep the line, and read the three-way
check as agreement-with-mlx-lm rather than proof of the pairing.
"""

import mlx.core as mx
from mlx_lm.models.rope_utils import initialize_rope

__all__ = ["DEFAULTS", "STYLES", "build", "default_style"]

# style name -> mlx's `traditional` flag (adjacent pairs instead of half-split)
_PAIRING = {"half": False, "interleaved": True}

# architectures that want the interleaved table (llama.cpp's rope type)
DEFAULTS = {"llama": "half", "qwen35": "interleaved", "qwen35moe": "interleaved"}

STYLES = tuple(sorted(_PAIRING))


def default_style(arch: str) -> str:
    """The style an architecture uses, ``half`` when we have no better answer."""
    return DEFAULTS.get(arch, "half")


def build(style: str, dims: int, theta: float, context_length: int):
    """The rotary for a style. ``dims`` is the rotated prefix, not the head."""
    if style not in _PAIRING:
        raise ValueError(f"no rope style {style!r} (have: {', '.join(STYLES)})")
    return initialize_rope(
        dims, theta, traditional=_PAIRING[style],
        max_position_embeddings=context_length,
    )


def apply(rope, x: mx.array, offset=0) -> mx.array:
    """Apply a rope, keeping the call site shape-agnostic."""
    return rope(x, offset)
