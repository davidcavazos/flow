"""The budget rules, from a spec built in place: no file, nothing loaded.

The clamp is the thing that once cost a 200-700 GB allocation, so it is the part worth pinning: a
budget under the floor is raised to the floor, a budget over the size of the set is lowered to the
set, and a budget that covers the set is full residency -- which charges the run guard nothing,
because the resident set already counts it.
"""

from pathlib import Path

from flow.runtime import stream
from flow.spec import ModelSpec, TensorRef

CONFIG = {"num_hidden_layers": 2, "num_experts": 256, "num_experts_per_tok": 8,
          "hidden_size": 1024}
EXPERTS = TensorRef(name="blk.0.ffn_gate_exps.weight", file="x", offset=4096,
                    nbytes=256 * 2048 * 576, shape=(256, 2048, 1024), dtype="q4_k",
                    target="model.layers.0.mlp.switch_mlp.gate_proj.weight")
TABLE = TensorRef(name="per_layer_token_embd.weight", file="x", offset=8192,
                  nbytes=100000 * 68, shape=(100000, 64), dtype="q8_0",
                  target="model.layers.0.per_layer_token_embd.weight")


def spec(kinds: dict) -> ModelSpec:
    return ModelSpec(path=Path("x"), config=CONFIG,
                     tensors={r.name: r for r in (EXPERTS, TABLE)},
                     stream_kinds=kinds)


def test_the_floor_is_two_calls_worth_of_slots():
    # 8 experts per token and a caller minimum of 16, and the floor is the larger of the two
    s = spec({EXPERTS.name: "expert"})
    assert s.top_k() == 8
    assert stream.minimum(s, {"min_slots": 16})["expert"] == 16 * 2048 * 576
    assert stream.minimum(s, {"min_slots": 8})["expert"] == 16 * 2048 * 576


def test_a_single_row_table_at_a_zero_budget_gets_a_staging_arena():
    s = spec({TABLE.name: "ngram"})
    # two q8_0 blocks is 68 bytes on the wire, and the staging arena is 8192 of them
    assert stream.minimum(s, {"min_slots": 16})["ngram"] == 8192 * 68
    assert stream.budgets(s, {"ngram_cache_gb": 0})["ngram"] == 8192 * 68
    assert stream.streaming(s, {"ngram_cache_gb": 0}) == {TABLE.name: "ngram"}
    assert stream.caches(s, {"ngram_cache_gb": 0}) == {"ngram": 8192 * 68}


def test_the_expert_cache_is_clamped_at_both_ends():
    s = spec({EXPERTS.name: "expert"})
    size, floor = stream.sizes(s)["expert"], stream.minimum(s, {"min_slots": 16})["expert"]
    base = {"min_slots": 16, "memory_limit_gb": 0.1, "pool_block_size_mb": 1}
    # the pool is what the limit leaves after the resident set and the prefill chunk's activations,
    # so the ceiling is measured against it rather than against the limit
    pool = stream.pool(s, base)
    middle = (floor + pool) // 2                            # between the floor and the ceiling
    ask = lambda gb: stream.expert_cache_max(s, {**base, "max_expert_cache_gb": gb})  # noqa: E731
    assert floor < middle < size
    assert ask(0.005) == floor                              # under the floor: raised to it
    assert ask(middle / 1e9) == middle                      # between: what it says
    assert ask(99) == pool - int(1e6)                       # over: capped at the pool less a block


def test_the_prefill_activations_come_out_of_the_pool():
    """The chunk's activations are reserved, not borrowed: the pool is what is left after them."""
    s = spec({EXPERTS.name: "expert"})
    base = {"min_slots": 16, "memory_limit_gb": 0.1, "pool_block_size_mb": 1}
    act = stream.prefill_act(s, base)
    assert act > 0
    assert stream.pool(s, base) == stream._pool_raw(s, base) - act
    # and the cost ledger charges them, so the fit check sees them
    assert stream.cost(s, base)["prefill"] == act


def test_the_expert_cache_shrinks_as_the_context_grows():
    s = spec({EXPERTS.name: "expert"})
    base = {"min_slots": 16, "memory_limit_gb": 0.1, "pool_block_size_mb": 1}
    pool = stream.pool(s, base)
    # the staging buffers and the cache share the pool: the cache is what staging leaves
    # (pool / (read_ahead + 2)), and as the KV grows it drops whole blocks, to the floor
    assert stream.budgets(s, base)["expert"] == max(pool // 4,
                                                   stream.minimum(s, base)["expert"])
    per_token = stream.per_token(s, base)
    grown = {**base, "memory_limit_gb": 0.1}
    # enough context that the KV eats most of the pool: the cache drops toward the floor
    ctx = int((pool - stream.minimum(s, base)["expert"]) / per_token)
    assert stream.expert_budget(s, grown, ctx) == stream.minimum(s, base)["expert"]


def test_a_kind_whose_budget_covers_the_set_is_resident_and_costs_nothing():
    s = spec({EXPERTS.name: "expert", TABLE.name: "ngram"})
    settings = {"min_slots": 16, "memory_limit_gb": 10, "ngram_cache_gb": 0.001}
    # max_expert_cache_gb unset and the pool is large, so the expert budget covers the set: the
    # experts are resident and charged nothing; the n-gram kind streams and is charged what it asked
    assert stream.streaming(s, settings) == {TABLE.name: "ngram"}
    assert stream.caches(s, settings) == {"ngram": int(0.001e9)}
