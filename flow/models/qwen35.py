"""qwen35 - the hybrid architecture: gated delta-net layers + gated attention.

Mirrors mlx-lm's ``qwen3_5`` (the reference implementation) with flow's building
blocks. Every layer takes its state as an argument and returns the new one:
attention layers carry ``[keys, values]``, delta-net layers carry
``[conv_state, recurrent_state]`` - both fixed size, so the decode step stays one
pure function of its arguments.
"""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from flow import cache, layers, rope
from flow.gguf import logical_dims, pyval

__all__ = ["Args", "Model", "args_from_metadata"]


@dataclass
class Args:
    n_layers: int
    hidden: int
    ffn: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rope_dims: int
    rope_theta: float
    eps: float
    vocab: int
    context_length: int
    interval: int  # every interval-th layer is full attention, the rest are linear
    num_v_heads: int
    num_k_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel: int
    mtp: bool = False  # the last block is the multi-token-prediction layer
    rope_style: str = "half"


def args_from_metadata(metadata: dict, shapes: dict) -> Args:
    """Config from the GGUF metadata, with the delta-net dims checked against the
    tensors (the generic SSM keys cannot tell heads from head dimensions)."""
    g = lambda key, default=None: pyval(metadata.get(f"qwen35.{key}", default))
    hidden, heads = g("embedding_length"), g("attention.head_count")

    conv_dim = logical_dims(shapes, "blk.0.attn_qkv.weight")[0]
    value_dim = logical_dims(shapes, "blk.0.attn_gate.weight")[0]
    num_v_heads = logical_dims(shapes, "blk.0.ssm_beta.weight")[0]
    head_v_dim = g("ssm.state_size")
    key_dim = (conv_dim - value_dim) // 2
    num_k_heads = g("ssm.group_count")

    assert value_dim == g("ssm.inner_size") * 1, "value_dim vs ssm.inner_size"
    assert head_v_dim == logical_dims(shapes, "blk.0.ssm_norm.weight")[0], "head_v_dim"
    assert key_dim % num_k_heads == 0, "key_dim not divisible by ssm.group_count"

    n_blocks = g("block_count")
    mtp = f"blk.{n_blocks - 1}.nextn.eh_proj.weight" in shapes

    return Args(
        n_layers=n_blocks - 1 if mtp else n_blocks,
        hidden=hidden,
        ffn=g("feed_forward_length"),
        n_heads=heads,
        n_kv_heads=g("attention.head_count_kv"),
        head_dim=g("attention.key_length"),
        rope_dims=g("rope.dimension_count"),
        rope_theta=g("rope.freq_base", g("rope.theta", 10000.0)),
        eps=g("attention.layer_norm_rms_epsilon", 1e-6),
        vocab=g("vocab_size"),
        context_length=g("context_length"),
        interval=g("full_attention_interval", 4),
        num_v_heads=num_v_heads,
        num_k_heads=num_k_heads,
        head_k_dim=key_dim // num_k_heads,
        head_v_dim=head_v_dim,
        conv_kernel=g("ssm.conv_kernel"),
        mtp=mtp,
        rope_style=rope.default_style(g("general.architecture", "qwen35")),
    )


class GatedDeltaNet(nn.Module):
    """Linear attention: causal depthwise conv + the gated delta rule."""

    def __init__(self, args: Args, arrays: dict, codecs: dict, shapes: dict, i: int):
        super().__init__()
        key_dim = args.head_k_dim * args.num_k_heads
        value_dim = args.head_v_dim * args.num_v_heads
        self.args = args
        self.key_dim, self.value_dim = key_dim, value_dim

        self.qkv = layers.linear(arrays, codecs, shapes, f"blk.{i}.attn_qkv.weight")
        self.z = layers.linear(arrays, codecs, shapes, f"blk.{i}.attn_gate.weight")
        self.b = layers.linear(arrays, codecs, shapes, f"blk.{i}.ssm_beta.weight")
        self.a = layers.linear(arrays, codecs, shapes, f"blk.{i}.ssm_alpha.weight")
        self.conv = nn.Conv1d(key_dim * 2 + value_dim, key_dim * 2 + value_dim,
                              args.conv_kernel, groups=key_dim * 2 + value_dim,
                              bias=False)
        self.conv.update({"weight": arrays[f"blk.{i}.ssm_conv1d.weight"].reshape(
            *logical_dims(shapes, f"blk.{i}.ssm_conv1d.weight"), 1)})
        self.A_log = arrays[f"blk.{i}.ssm_a"]
        self.dt_bias = arrays[f"blk.{i}.ssm_dt.bias"]
        self.norm = layers.GatedRMSNorm(arrays[f"blk.{i}.ssm_norm.weight"], args.eps)
        self.out = layers.linear(arrays, codecs, shapes, f"blk.{i}.ssm_out.weight")

    def new_state(self, capacity: int) -> list:
        """``[conv_state, recurrent_state]`` - both fixed size, so no capacity."""
        keep = self.args.conv_kernel - 1
        return [
            mx.zeros((1, keep, self.conv.weight.shape[0])),
            mx.zeros((1, self.args.num_v_heads, self.args.head_v_dim,
                      self.args.head_k_dim)),
        ]

    def __call__(self, x: mx.array, state: list, offset=0) -> tuple:
        B, L, _ = x.shape
        a = self.args
        qkv, z, b, alpha = self.qkv(x), self.z(x), self.b(x), self.a(x)

        conv_input = mx.concatenate([state[0], qkv], axis=1)
        conv_out = nn.silu(self.conv(conv_input))

        split = [self.key_dim, 2 * self.key_dim]
        parts = mx.split(conv_out, split, axis=-1)
        q = parts[0].reshape(B, L, a.num_k_heads, a.head_k_dim)
        k = parts[1].reshape(B, L, a.num_k_heads, a.head_k_dim)
        v = parts[2].reshape(B, L, a.num_v_heads, a.head_v_dim)

        q, k = normalize_qk(q, k, inv_scale=a.head_k_dim**-0.5, eps=1e-6)
        if a.num_v_heads > a.num_k_heads:
            # Grouped keys: value head v reads key head v % num_k_heads, so the
            # key heads tile across the value groups. (mlx-lm, mlx-vlm and HF
            # all repeat_interleave instead - each key head serving a run of
            # value heads - which is what the reference code does and what
            # breaks coherence on the 4B. llama.cpp tiles, and tiles right.)
            factor = a.num_v_heads // a.num_k_heads
            q, k = mx.tile(q, (1, 1, factor, 1)), mx.tile(k, (1, 1, factor, 1))
        out, recurrent = gated_delta_update(q, k, v, alpha, b, self.A_log,
                                            self.dt_bias, state[1], mask=None)

        out = self.norm(out.reshape(B, L, a.num_v_heads, a.head_v_dim), z.reshape(
            B, L, a.num_v_heads, a.head_v_dim))
        out = self.out(out.reshape(B, L, -1))

        keep = a.conv_kernel - 1
        new_state = [mx.contiguous(conv_input[:, -keep:, :]), recurrent]
        return out, new_state


class DecoderBlock(nn.Module):
    """One block. The tensor inventory says which kind it is: blocks with
    ``attn_qkv`` are delta-net, blocks with ``attn_q`` are attention."""

    def __init__(self, args: Args, arrays: dict, codecs: dict, shapes: dict, i: int):
        super().__init__()
        self.is_linear = f"blk.{i}.attn_qkv.weight" in shapes
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args, arrays, codecs, shapes, i)
        else:
            self.self_attn = layers.GatedAttention(
                args,
                layers.linear(arrays, codecs, shapes, f"blk.{i}.attn_q.weight"),
                layers.linear(arrays, codecs, shapes, f"blk.{i}.attn_k.weight"),
                layers.linear(arrays, codecs, shapes, f"blk.{i}.attn_v.weight"),
                layers.linear(arrays, codecs, shapes, f"blk.{i}.attn_output.weight"),
                layers.rms_norm(arrays, shapes, f"blk.{i}.attn_q_norm.weight", args.eps),
                layers.rms_norm(arrays, shapes, f"blk.{i}.attn_k_norm.weight", args.eps),
            )
        self.input_layernorm = layers.rms_norm(
            arrays, shapes, f"blk.{i}.attn_norm.weight", args.eps)
        self.post_attention_layernorm = layers.rms_norm(
            arrays, shapes, f"blk.{i}.post_attention_norm.weight", args.eps)
        self.mlp = layers.MLP(
            layers.linear(arrays, codecs, shapes, f"blk.{i}.ffn_gate.weight"),
            layers.linear(arrays, codecs, shapes, f"blk.{i}.ffn_up.weight"),
            layers.linear(arrays, codecs, shapes, f"blk.{i}.ffn_down.weight"),
        )

    def __call__(self, x: mx.array, state: list, offset) -> tuple:
        if self.is_linear:
            r, state = self.linear_attn(self.input_layernorm(x), state)
        else:
            r, state = self.self_attn(self.input_layernorm(x), state, offset)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h)), state


class Model(nn.Module):
    """``(tokens, states, offset, n_last) -> (logits, states)``."""

    def __init__(self, args: Args, arrays: dict, codecs: dict, shapes: dict,
                 mtp: bool = False):
        super().__init__()
        self.args = args
        self.mtp = mtp and args.mtp
        self.embed_tokens = layers.embedding(arrays, codecs, shapes, "token_embd.weight")
        self.layers = [DecoderBlock(args, arrays, codecs, shapes, i)
                       for i in range(args.n_layers)]
        if self.mtp:
            i = args.n_layers  # the MTP block is the last block in the file
            self.mtp_block = DecoderBlock(args, arrays, codecs, shapes, i)
            self.enorm = layers.rms_norm(arrays, shapes, f"blk.{i}.nextn.enorm.weight", args.eps)
            self.hnorm = layers.rms_norm(arrays, shapes, f"blk.{i}.nextn.hnorm.weight", args.eps)
            self.eh_proj = layers.linear(arrays, codecs, shapes,
                                         f"blk.{i}.nextn.eh_proj.weight")
            self.shared_head_norm = layers.rms_norm(
                arrays, shapes, f"blk.{i}.nextn.shared_head_norm.weight", args.eps)
        self.norm = layers.rms_norm(arrays, shapes, "output_norm.weight", args.eps)
        self.tied = "output.weight" not in arrays  # the head is the embedding table
        if not self.tied:
            self.lm_head = layers.linear(arrays, codecs, shapes, "output.weight")

    def new_states(self, capacity: int) -> list:
        """One state per layer, sized for ``capacity`` positions."""
        return [
            layer.linear_attn.new_state(capacity) if layer.is_linear
            else cache.new_kv_state(1, self.args.n_kv_heads, self.args.head_dim, capacity)
            for layer in self.layers
        ]

    def forward(self, tokens, states, offset=0, n_last=0):
        """Run the blocks. Returns the hidden state before the final norm (what
        the MTP layer wants) and the new states. ``n_last=0`` keeps every
        position; ``n_last=1`` keeps only the last one."""
        x = self.embed_tokens(tokens)
        new_states = []
        for block, state in zip(self.layers, states):
            x, state = block(x, state, offset)
            new_states.append(state)
        return (x[:, -n_last:] if n_last else x), new_states

    def head(self, x):
        return self.embed_tokens.as_linear(x) if self.tied else self.lm_head(x)

    def mtp_states(self, capacity: int) -> list:
        """The MTP block's own state (it is an attention block)."""
        a = self.args
        return [cache.new_kv_state(1, a.n_kv_heads, a.head_dim, capacity)]

    def mtp_prefill(self, ids, hidden, states) -> list:
        """Fill the drafter's cache with the prompt. Its input at position ``i`` is
        (embedding of the token at ``i + 1``, the model's hidden at ``i``), so the
        prompt is one shift off the main model's. ``hidden`` covers every prompt
        position; the last one is saved for the first real draft."""
        x = self.eh_proj(mx.concatenate(
            [self.enorm(self.embed_tokens(mx.array([ids[1:]]))),
             self.hnorm(hidden[:, :-1])], axis=-1))
        _, state = self.mtp_block(x, states[0], 0)
        return [state]

    def mtp_step(self, token, hidden, states, offset) -> tuple:
        """Draft one token: (embedding of the last token, the model's hidden
        state at the previous position) through the MTP block and the shared head.
        Returns ``(logits, hidden, states)`` - the hidden is what the next link in
        a draft chain feeds on, the block's own output standing in for the main
        model's hidden state at the position just written."""
        x = self.eh_proj(mx.concatenate(
            [self.enorm(self.embed_tokens(token)), self.hnorm(hidden)], axis=-1))
        x, state = self.mtp_block(x, states[0], offset)
        return self.head(self.shared_head_norm(x)), x, [state]

    def __call__(self, tokens, states, offset=0, n_last=1):
        x, new_states = self.forward(tokens, states, offset, n_last)
        x = self.norm(x)
        if n_last:
            x = x[:, -n_last:]
        return self.head(x), new_states
