"""KV cache state.

Pure: a cache is a list of ``[keys, values]`` arrays, one entry per layer, and
the step that writes to it returns the new entry instead of mutating it. That
keeps the decode step a plain function of its arguments, so it can be compiled -
and it is what lets the state become q8_0 wire bytes later (mlx-kquant decodes
gathered rows per block), which is the plan for the default cache at scale.
"""

import mlx.core as mx
from mlx_lm.models.base import create_causal_mask

__all__ = ["attend_inputs", "new_cache", "new_kv_state", "update"]


def new_kv_state(batch: int, n_kv_heads: int, head_dim: int, capacity: int) -> list:
    """One layer's zero-filled ``[keys, values]``, sized up front, never grown."""
    shape = (batch, n_kv_heads, capacity, head_dim)
    return [mx.zeros(shape), mx.zeros(shape)]


def new_cache(n_layers: int, n_kv_heads: int, head_dim: int, capacity: int) -> list:
    """One ``[keys, values]`` state per layer."""
    return [new_kv_state(1, n_kv_heads, head_dim, capacity) for _ in range(n_layers)]


def update(entry: list, k: mx.array, v: mx.array, offset) -> list:
    """Write one row of keys/values at ``offset``, returning the new entry."""
    start = mx.array([offset])
    return [
        mx.slice_update(entry[0], k, start, (2,)),
        mx.slice_update(entry[1], v, start, (2,)),
    ]


def attend_inputs(entry: list, length: int, offset) -> tuple:
    """``(keys, values, mask)`` for the positions this step may attend to.

    Query ``i`` sits at absolute position ``offset + i`` and may attend to keys
    up to and including it. Eager steps slice the cache to the used prefix and
    take the mask from mlx-lm's reference helper; a compiled step needs static
    shapes, so it keeps the whole (preallocated) buffer and masks the tail.
    """
    if not isinstance(offset, int):
        mask = mx.arange(entry[0].shape[2]) <= offset + mx.arange(length).reshape(length, 1)
        return entry[0], entry[1], mask
    used = (entry[0][:, :, : offset + length], entry[1][:, :, : offset + length])
    return used[0], used[1], create_causal_mask(length, offset)
