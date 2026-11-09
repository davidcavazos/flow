"""Flow: a small streaming inference engine for MLX.

Public surface:

    from flow import load, generate, Tokenizer

``generate`` streams: iterate it for one chunk per token, and the run's numbers
land on ``stream.stats`` when it ends (see ``flow/generate.py``).

Layers dispatch per tensor: GGML-quantized tensors go through mlx-kquant's
native-codec ops, float tensors through stock MLX modules.
"""

from .generate import Chunk, Stats, Stream, decode_step, generate, prefill
from .loader import load
from .tokenizer import Tokenizer

__all__ = ["Chunk", "Stats", "Stream", "Tokenizer", "decode_step", "generate",
    "load", "prefill"]
