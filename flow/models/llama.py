"""llama - the reference architecture, assembled from flow's building blocks."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from flow import cache, layers, rope
from flow.gguf import pyval

__all__ = ["Args", "Model", "args_from_metadata"]


@dataclass
class Args:
    n_layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rope_dims: int
    rope_theta: float
    eps: float
    vocab: int
    context_length: int
    rope_style: str = "half"


def args_from_metadata(metadata: dict, shapes: dict | None = None) -> Args:
    g = lambda key, default=None: pyval(metadata.get(f"llama.{key}", default))
    hidden, heads = g("embedding_length"), g("attention.head_count")
    return Args(
        n_layers=g("block_count"),
        hidden=hidden,
        n_heads=heads,
        n_kv_heads=g("attention.head_count_kv", heads),
        head_dim=hidden // heads,
        rope_dims=g("rope.dimension_count", hidden // heads),
        rope_theta=g("rope.theta", 10000.0),
        eps=g("attention.layer_norm_rms_epsilon", 1e-5),
        vocab=g("vocab_size"),
        context_length=g("context_length"),
        rope_style=rope.default_style(metadata.get("general.architecture", "llama")),
    )


class DecoderBlock(nn.Module):
    def __init__(self, args: Args, arrays: dict, codecs: dict, shapes: dict, i: int):
        super().__init__()
        t = lambda role: layers.linear(arrays, codecs, shapes, f"blk.{i}.{role}.weight")
        n = lambda role, mod: mod(arrays, shapes, f"blk.{i}.{role}.weight", args.eps)
        self.input_layernorm = n("attn_norm", layers.rms_norm)
        self.post_attention_layernorm = n("ffn_norm", layers.rms_norm)
        self.self_attn = layers.Attention(
            args, t("attn_q"), t("attn_k"), t("attn_v"), t("attn_output")
        )
        self.mlp = layers.MLP(t("ffn_gate"), t("ffn_up"), t("ffn_down"))

    def __call__(self, x: mx.array, kv: list, offset) -> tuple:
        h, kv = self.self_attn(self.input_layernorm(x), kv, offset)
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, kv


class Model(nn.Module):
    """``(tokens, caches, offset, n_last) -> (logits, caches)``.

    ``caches`` is one ``[keys, values]`` entry per layer; the model returns new
    ones rather than mutating the caller's, which is what lets the decode step be
    a pure function.
    """

    def new_states(self, capacity: int) -> list:
        return [cache.new_kv_state(1, self.args.n_kv_heads, self.args.head_dim, capacity)
                for _ in range(self.args.n_layers)]

    def __init__(self, args: Args, arrays: dict, codecs: dict, shapes: dict,
                 mtp: bool = False):
        super().__init__()
        self.args = args
        self.embed_tokens = layers.embedding(arrays, codecs, shapes, "token_embd.weight")
        self.layers = [DecoderBlock(args, arrays, codecs, shapes, i)
                       for i in range(args.n_layers)]
        self.norm = layers.rms_norm(arrays, shapes, "output_norm.weight", args.eps)
        self.lm_head = layers.linear(arrays, codecs, shapes, "output.weight")

    def forward(self, tokens, states, offset=0, n_last=0):
        """The blocks, without the final norm. Part of the interface the generate
        loop uses (``forward`` / ``head`` / ``norm``), which is all an architecture
        has to provide."""
        x = self.embed_tokens(tokens)
        new_states = []
        for block, kv in zip(self.layers, states):
            x, kv = block(x, kv, offset)
            new_states.append(kv)
        return (x[:, -n_last:] if n_last else x), new_states

    def head(self, x):
        return self.lm_head(x)

    def __call__(self, tokens, caches, offset=0, n_last=1):
        x, new_caches = self.forward(tokens, caches, offset, n_last)
        return self.head(self.norm(x)), new_caches
