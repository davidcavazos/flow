"""The budget rules, from a spec built in place: no file, nothing loaded.

The clamp is the thing that once cost a 200-700 GB allocation, so it is the part worth pinning: a
budget under the floor is raised to the floor, a budget over the size of the set is lowered to the
set, and a budget that covers the set is full residency -- which charges the run guard nothing,
because the resident set already counts it.
"""

from pathlib import Path

from flow.runtime import stream
from flow.spec import ModelSpec, TensorRef

CONFIG = {"num_hidden_layers": 2, "num_experts": 256, "num_experts_per_tok": 8}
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


def test_a_budget_is_clamped_at_both_ends():
    s = spec({EXPERTS.name: "expert"})
    size, floor = stream.sizes(s)["expert"], stream.minimum(s, {"min_slots": 16})["expert"]
    settings = lambda gb: {"min_slots": 16, "expert_cache_gb": gb}      # noqa: E731
    assert floor < int(0.1e9) < size                            # the middle is between the two ends
    assert stream.budgets(s, settings(0))["expert"] == floor     # under: raised to the floor
    assert stream.budgets(s, settings(0.1))["expert"] == int(0.1e9)      # between: what it says
    assert stream.budgets(s, settings(99))["expert"] == size     # over: lowered to the set
    assert stream.budgets(s, settings(-1))["expert"] == size     # negative: full residency


def test_a_kind_whose_budget_covers_the_set_is_resident_and_costs_nothing():
    s = spec({EXPERTS.name: "expert", TABLE.name: "ngram"})
    settings = {"min_slots": 16, "expert_cache_gb": 99, "ngram_cache_gb": 0.001}
    # the experts' budget covers the set, so they are resident and charged nothing; the n-gram kind
    # is above its floor and below its size, so it streams and is charged what it asked for
    assert stream.streaming(s, settings) == {TABLE.name: "ngram"}
    assert stream.caches(s, settings) == {"ngram": int(0.001e9)}
