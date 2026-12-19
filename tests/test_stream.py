"""The budget rules, from a spec built in place: no file, nothing loaded.

The clamp is the thing that once cost a 200-700 GB allocation, so it is the part worth pinning: a
budget under the floor is raised to the floor, a budget over the size of the set is lowered to the
set, and a budget that covers the set is full residency -- which charges the run guard nothing,
because the resident set already counts it.
"""

from pathlib import Path

from flow.runtime import store, stream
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


# the activation estimate against four checkpoints, measured as the peak difference against the
# batch (one chunk per run, fixed expert cache). Under-reserving is the dangerous direction -- mlx
# thrashes, then swaps -- so the estimate is held near the measurement, and the slack belongs to the
# headroom, not to a fudge factor here.
MEASURED = (
    # (the config that matters, measured MB per token)
    ({"hidden_size": 2048, "num_attention_heads": 16, "head_dim": 256, "num_key_value_heads": 2,
      "num_experts_per_tok": 8, "moe_intermediate_size": 512, "linear_num_value_heads": 32,
      "linear_value_head_dim": 128, "linear_key_head_dim": 128}, 1.637),      # qwen4-35b MoE
    ({"hidden_size": 2048, "num_attention_heads": 32, "head_dim": 64,
      "num_key_value_heads": 8, "intermediate_size": 8192}, 0.143),           # llama, dense
    ({"hidden_size": 1024, "num_attention_heads": 8, "head_dim": 256,
      "num_key_value_heads": 2, "intermediate_size": 3584, "linear_num_value_heads": 16,
      "linear_value_head_dim": 128, "linear_key_head_dim": 128}, 0.417),      # qwen3.5-0.8b
    ({"hidden_size": 2560, "num_attention_heads": 16, "head_dim": 256,
      "num_key_value_heads": 4, "intermediate_size": 9216, "linear_num_value_heads": 32,
      "linear_value_head_dim": 128, "linear_key_head_dim": 128}, 0.966),      # qwen3.5-4b
)


def config_spec(config: dict) -> ModelSpec:
    return ModelSpec(path=Path("x"), config=config)


def test_the_activation_estimate_tracks_the_measurement():
    """Derived from the config, and near what the machine measures -- the flat per-hidden constant
    this replaced was 1.3-14.7x, and 15x too large on a plain dense model."""
    for config, mb in MEASURED:
        estimate = stream.act_per_token(config_spec(config)) / 1e6
        assert 0.5 < estimate / mb < 3.0, (config, estimate, mb)


def test_the_layer_count_does_not_enter_the_activation_estimate():
    """The peak is the widest layer's working set, not the sum over layers: mlx frees each layer's
    tensors before the next and serves the next from the same cached buffers. Resetting the peak
    before every layer of a 40-layer model reports zero for all of them."""
    config = {"hidden_size": 2048, "num_attention_heads": 16, "head_dim": 256,
              "num_key_value_heads": 2, "intermediate_size": 8192}
    assert stream.act_per_token(config_spec({**config, "num_hidden_layers": 8})) \
        == stream.act_per_token(config_spec({**config, "num_hidden_layers": 128}))


def test_the_linear_attention_state_is_the_term_that_dominates_a_hybrid():
    """The gated-delta-net kernel keeps one recurrent state per token of the chunk, so a hybrid's
    cost is its state, not its projections -- which is why the Qwen family reads at megabytes per
    token and a plain dense model at kilobytes."""
    base = {"hidden_size": 2048, "num_attention_heads": 16, "head_dim": 256,
            "num_key_value_heads": 2, "intermediate_size": 8192}
    plain = stream.act_per_token(config_spec(base))
    hybrid = stream.act_per_token(config_spec({**base, "linear_num_value_heads": 32,
                                               "linear_value_head_dim": 128,
                                               "linear_key_head_dim": 128}))
    assert hybrid > 10 * plain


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


def test_the_token_cycle_is_the_cache_size_decode_needs_and_the_plateau_never_falls_below_it():
    s = spec({EXPERTS.name: "expert"})
    base = {"min_slots": 16}
    per_expert = stream.sizes(s)["expert"] / s.summary()["experts"]
    # one token cycle: top_k experts' worth of wire bytes
    assert stream.token_cycle_bytes(s, base) == 8 * per_expert
    # below it the cache evicts what it is about to read, so the rebuild target is the larger of the
    # cycle and the routable floor -- and more cycles ask for more
    assert stream.plateau(s, base) == max(8 * per_expert,
                                          stream.minimum(s, base)["expert"])
    assert stream.plateau(s, {**base, "expert_cache_cycles": 4}) == \
        max(4 * 8 * per_expert, stream.minimum(s, base)["expert"])


def test_the_prefill_plan_drops_the_cache_only_when_the_wider_chunk_pays():
    """The cache is a decode lever -- routing is near-uniform, so its size barely moves the prefill
    hit rate -- but its memory is what a wide chunk needs. So the plan prices the wider chunk
    against the rebuild, and only a long prompt pays for it."""
    s = spec({EXPERTS.name: "expert"})
    base = {"min_slots": 16, "memory_limit_gb": 4.0, "pool_block_size_mb": 1,
            "prefill_read_ahead": 0}
    params = stream.pool_params(s, base)
    short = stream.plan_prefill(s, base, 64, params)
    long = stream.plan_prefill(s, base, 200000, params)
    assert short["cache"] is None and short["batch"] == stream.prefill_batch(s, base)
    assert long["cache"] is not None and long["batch"] > short["batch"]
    # the rebuild is what the pool allows at this context, and never below the plateau
    assert long["rebuild"] >= stream.plateau(s, base)
    # and both modes override the arithmetic
    assert stream.plan_prefill(s, {**base, "cache_for_prefill": "keep"}, 200000, params)["cache"] \
        is None
    assert stream.plan_prefill(s, {**base, "cache_for_prefill": "drop"}, 64, params)["cache"] \
        is not None


def test_the_cache_chunk_split_moves_the_chunk_and_never_below_the_floor():
    """``expert_cache_share`` is the cache's share of the room; the chunk takes the rest. Prefill is
    measured ~3x more sensitive to it than decode, so the balanced default sits below half. The
    cache's floor is hard: a share that asks for less still gets the routable minimum."""
    s = spec({EXPERTS.name: "expert"})
    base = {"min_slots": 16, "memory_limit_gb": 0.1, "pool_block_size_mb": 1,
            "prefill_read_ahead": 0}
    floor = stream.minimum(s, base)["expert"]
    chunks = {share: stream.prefill_batch(s, {**base, "expert_cache_share": share})
              for share in (0.0, 0.4, 0.8)}
    assert chunks[0.0] > chunks[0.4] > chunks[0.8]        # more cache, smaller chunk
    assert chunks[0.8] >= stream.BATCH_MIN
    # and the cache the share leaves is never below the floor
    for share in (0.0, 0.4, 0.8, 1.0):
        settings = {**base, "expert_cache_share": share}
        assert stream.expert_cache_max(s, settings) >= floor


def test_a_resize_is_worth_it_only_when_the_prompt_is_long():
    """A resize empties the cache, so the prefill starts cold either way; what it buys is the wider
    chunk. Minutes-long prefills pay for it, seconds-long ones do not -- the token count is known
    before the prefill starts, so this is arithmetic."""
    s = spec({EXPERTS.name: "expert"})
    base = {"min_slots": 16, "memory_limit_gb": 4.0, "pool_block_size_mb": 1,
            "prefill_read_ahead": 0}
    params = stream.pool_params(s, base)
    short = stream.plan_prefill(s, base, 200, params)
    long = stream.plan_prefill(s, base, 200000, params)
    assert short["cache"] is None, short["why"]
    assert long["cache"] is not None, long["why"]
    assert long["batch"] > short["batch"]


def test_an_unknown_cache_for_prefill_is_a_typo_and_says_so():
    s = spec({EXPERTS.name: "expert"})
    params = stream.pool_params(s, {"min_slots": 16, "memory_limit_gb": 0.1})
    try:
        stream.plan_prefill(s, {"cache_for_prefill": "maybe"}, 1000, params)
        raise AssertionError("accepted a mode it cannot price")
    except ValueError as e:
        assert "auto, keep or drop" in str(e)


def test_a_kind_whose_budget_covers_the_set_is_resident_and_costs_nothing():
    s = spec({EXPERTS.name: "expert", TABLE.name: "ngram"})
    settings = {"min_slots": 16, "memory_limit_gb": 10, "ngram_cache_gb": 0.001}
    # max_expert_cache_gb unset and the pool is large, so the expert budget covers the set: the
    # experts are resident and charged nothing; the n-gram kind streams and is charged what it asked
    assert stream.streaming(s, settings) == {TABLE.name: "ngram"}
    assert stream.caches(s, settings) == {"ngram": int(0.001e9)}


def test_a_fused_gate_up_stack_groups_without_a_projection():
    """An MoE that stores gate and up as one tensor (gemma's spelling) has no projection to key a
    group on; the group is keyed on the tensor it is, and its items are the experts."""
    fused = TensorRef(name="blk.0.ffn_gate_up_exps.weight", file="x", offset=0,
                      nbytes=128 * 1024 * 512, shape=(128, 1024, 512), dtype="q4_0",
                      target="model.layers.0.mlp.experts.gate_up_proj.weight")
    s = ModelSpec(path=Path("x"), config=CONFIG, tensors={fused.name: fused},
                  stream_kinds={fused.name: "expert"})
    groups = store.groups_of(s, [fused.name], "expert")
    assert list(groups) == ["layers.0.fused.weight"]
    assert len(groups["layers.0.fused.weight"]["items"]) == 128
