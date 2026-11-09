"""Building blocks: one module per role, dispatching per tensor.

Quantized tensors are mlx-kquant modules (native GGML codecs, wire bytes stored
as ``weight``); float tensors are stock ``mlx.nn``. The model assembles these and
never looks at a codec.
"""

import mlx.core as mx
import mlx.nn as nn
from mlx_kquant.nn import KQuantEmbedding, KQuantLinear
from mlx_lm.models.activations import precise_swiglu, swiglu
from mlx_lm.models.base import scaled_dot_product_attention

from . import cache, rope
from .gguf import logical_dims, scales_for

__all__ = [
    "Attention", "GatedAttention", "GatedRMSNorm", "MLP",
    "embedding", "linear", "rms_norm",
]


def linear(arrays: dict, codecs: dict, shapes: dict, name: str) -> nn.Module:
    """A linear layer for a GGUF tensor."""
    out, in_ = logical_dims(shapes, name)
    if name in codecs:
        layer = KQuantLinear(in_, out, False, codecs[name])
        layer.update({"weight": arrays[name], "scales": scales_for(arrays, name)})
    else:
        layer = nn.Linear(in_, out, bias=False)
        layer.update({"weight": arrays[name]})
    return layer


def embedding(arrays: dict, codecs: dict, shapes: dict, name: str) -> nn.Module:
    """An embedding for a GGUF tensor - gathers rows, dequantizes what is used."""
    n, dims = logical_dims(shapes, name)
    if name in codecs:
        layer = KQuantEmbedding(n, dims, codecs[name], out_dtype=mx.float32)
        layer.update({"weight": arrays[name], "scales": scales_for(arrays, name)})
    else:
        layer = nn.Embedding(n, dims)
        layer.update({"weight": arrays[name]})
    return layer


def rms_norm(arrays: dict, shapes: dict, name: str, eps: float) -> nn.Module:
    layer = nn.RMSNorm(logical_dims(shapes, name)[0], eps=eps)
    layer.update({"weight": arrays[name]})
    return layer


class Attention(nn.Module):
    """Grouped-query attention. ``kv`` is this layer's cache entry, in and out."""

    def __init__(self, args, q: nn.Module, k: nn.Module, v: nn.Module, o: nn.Module):
        super().__init__()
        self.n_heads, self.n_kv_heads = args.n_heads, args.n_kv_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.q, self.k, self.v, self.o = q, k, v, o
        self.rope = rope.build(args.rope_style, args.rope_dims, args.rope_theta,
                               args.context_length)

    def __call__(self, x: mx.array, kv: list, offset) -> tuple:
        B, L, _ = x.shape
        q = self.q(x).reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        k = self.k(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = self.v(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)

        kv = cache.update(kv, k, v, offset)
        k, v, mask = cache.attend_inputs(kv, L, offset)
        out = scaled_dot_product_attention(q, k, v, None, scale=self.scale, mask=mask)
        return self.o(out.transpose(0, 2, 1, 3).reshape(B, L, -1)), kv


class GatedAttention(nn.Module):
    """Gated attention (qwen3-next style): q/k norms, partial rope, output gate."""

    def __init__(self, args, q, k, v, o, q_norm, k_norm):
        super().__init__()
        self.n_heads, self.n_kv_heads = args.n_heads, args.n_kv_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.q, self.k, self.v, self.o = q, k, v, o
        self.q_norm, self.k_norm = q_norm, k_norm
        self.rope = rope.build(args.rope_style, args.rope_dims, args.rope_theta,
                               args.context_length)

    def __call__(self, x: mx.array, kv: list, offset) -> tuple:
        B, L, _ = x.shape
        queries, gate = mx.split(
            self.q(x).reshape(B, L, self.n_heads, -1), 2, axis=-1
        )
        keys = self.k(x).reshape(B, L, self.n_kv_heads, -1)
        values = self.v(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys).transpose(0, 2, 1, 3)
        queries, keys = self.rope(queries, offset=offset), self.rope(keys, offset=offset)

        kv = cache.update(kv, keys, values, offset)
        k, v, mask = cache.attend_inputs(kv, L, offset)
        out = scaled_dot_product_attention(queries, k, v, None, scale=self.scale,
                                           mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o(out * mx.sigmoid(gate.reshape(B, L, -1))), kv


class GatedRMSNorm(nn.Module):
    """RMSNorm whose output is gated by a second stream (SwiGLU)."""

    def __init__(self, weight: mx.array, eps: float):
        super().__init__()
        self.weight, self.eps = weight, eps

    def __call__(self, x: mx.array, gate: mx.array | None = None):
        normalized = mx.fast.rms_norm(x, self.weight, self.eps)
        return normalized if gate is None else precise_swiglu(x, gate, normalized)


class MLP(nn.Module):
    """SwiGLU feed forward."""

    def __init__(self, gate: nn.Module, up: nn.Module, down: nn.Module):
        super().__init__()
        self.gate, self.up, self.down = gate, up, down

    def __call__(self, x: mx.array) -> mx.array:
        return self.down(swiglu(self.gate(x), self.up(x)))
