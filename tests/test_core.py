"""The pure core: Settings resolution, the plan's decisions, and serialization round-trips.

No file, nothing loaded -- the spec is built in place, the config is a temp file.
"""

from pathlib import Path

import pytest

from flow.plan import ModelPlan, PlanError, build
from flow.settings import Settings, resolve
from flow.spec import ModelSpec, Slice, TensorRef
from flow.tokenizer import Tokenizer

CONFIG = {"num_hidden_layers": 2, "num_experts": 256, "num_experts_per_tok": 8,
          "hidden_size": 1024, "vocab_size": 1000, "max_position_embeddings": 4096}
EXPERTS = TensorRef(name="blk.0.ffn_gate_exps.weight", file="x", offset=4096,
                    nbytes=256 * 2048 * 576, shape=(256, 2048, 1024), dtype="q4_k",
                    target="model.layers.0.mlp.switch_mlp.gate_proj.weight")


def spec(**over) -> ModelSpec:
    base = dict(path=Path("x"), config=CONFIG, supported=True,
                tensors={EXPERTS.name: EXPERTS}, stream_kinds={EXPERTS.name: "expert"},
                resident_bytes=EXPERTS.nbytes)
    return ModelSpec(**{**base, **over})


# -- Settings -------------------------------------------------------------------

def test_resolution_chain_request_over_model_over_top_over_defaults(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        'context_size = 100\n'
        'temperature = 0.5\n'
        '\n[models.m]\n'
        'model_path = "m.gguf"\n'
        'context_size = 200\n'
        'seed = 7\n')
    # top-level over defaults
    s = resolve(config_path=cfg)
    assert (s.context_size, s.temperature, s.seed) == (100, 0.5, 0)
    # the model table over the top level; model_path is not a setting
    s = resolve(config_path=cfg, model="m")
    assert (s.context_size, s.seed) == (200, 7)
    # the request over everything, and only where it set something
    s = resolve(config_path=cfg, model="m", request={"context_size": 300, "temperature": None})
    assert (s.context_size, s.temperature) == (300, 0.5)


def test_merged_is_pure_and_skips_unset():
    s = Settings()
    t = s.merged(temperature=0.0, top_p=None)
    assert s.temperature is None and s is not t
    assert t.temperature == 0.0          # 0.0 is a setting, not "unset"
    assert t.top_p is None


def test_unknown_setting_is_a_typo_and_says_so():
    with pytest.raises(ValueError, match="unknown setting"):
        Settings.from_dict({"context_siz": 10})


def test_settings_round_trip():
    assert Settings.from_dict(Settings(temperature=0).to_dict()) == Settings(temperature=0)


# -- the plan -------------------------------------------------------------------

def test_an_unsupported_spec_is_rejected_with_its_gaps():
    p = build(spec(supported=False, gaps=["no qwen4_exp module"]))
    assert not p.fits and "no qwen4_exp module" in p.reason
    with pytest.raises(PlanError):
        p.load()


def test_a_model_over_the_limit_does_not_fit_and_says_what_it_cost():
    p = build(spec(), Settings(memory_limit_gb=0.001))
    assert not p.fits and "does not fit" in p.reason
    assert p.cost["weights"] == EXPERTS.nbytes      # the resident set is the floor of the cost
    assert p.cost["total"] >= EXPERTS.nbytes


def test_a_model_under_the_limit_fits():
    p = build(spec(), Settings(memory_limit_gb=100))
    assert p.fits and not p.reason


def test_no_limit_always_fits():
    assert build(spec(), Settings(memory_limit_gb=None)).fits


def test_the_plan_carries_the_clamped_budgets_and_the_args():
    p = build(spec(), Settings(max_expert_cache_gb=99, memory_limit_gb=None))
    size = EXPERTS.nbytes                      # a budget over the set is full residency
    assert p.budgets["expert"] == size
    assert p.cost["arenas"] == 0               # resident, so nothing to stream
    assert p.args["max_kv_size"] == 4096       # no limit: the model's own context length
    assert "verbose" not in p.args          # the prefill bar is the engine's, gated by the level


def test_the_context_is_resolved_against_the_budget():
    # a 12 GB expert set over a 2 GB resident set: the pool, not the model's limit, sets the context
    big = TensorRef(name="blk.0.ffn_gate_exps.weight", file="x", offset=4096,
                    nbytes=12 * 1000**3, shape=(256, 4096, 4096), dtype="q4_k",
                    target="model.layers.0.mlp.switch_mlp.gate_proj.weight")
    s = ModelSpec(path=Path("x"), config={**CONFIG, "max_position_embeddings": 262144},
                  supported=True, tensors={big.name: big}, stream_kinds={big.name: "expert"},
                  resident_bytes=2 * 1000**3)
    # 3.5 GB, not 3: the read-ahead pipeline stages `ahead + 1` buffers, so a deeper one costs pool
    # and at 3 GB this plan stops fitting at all
    p = build(s, Settings(memory_limit_gb=3.5))
    assert 0 < p.context_size == p.max_context < 262144   # the budget binds, not the model's limit
    assert p.max_context % 64 == 0                        # aligned to the KV block boundary
    assert p.args["max_kv_size"] == p.context_size
    # an ask under the budget is respected; one over it is clamped
    assert build(s, Settings(memory_limit_gb=100, context_size=100)).context_size == 100
    assert build(s, Settings(memory_limit_gb=3.5, context_size=1000000)).context_size \
        == p.max_context


def test_an_expert_the_store_cannot_group_is_a_gap():
    # no layer in its name, so nothing would ever resolve it -- the model is not supported
    from flow.inspect import mark_supported, sizes

    # an expert name the planner detects and the store's own regexes do not: no projection to key on
    stray = TensorRef(name="blk.0.weird.weight", file="x", offset=0, nbytes=4096,
                      shape=(256, 2048, 1024), dtype="q4_k",
                      target="model.layers.0.mlp.experts.weight")
    s = sizes(spec(tensors={stray.name: stray}, stream_kinds={stray.name: "expert"},
                   resident_bytes=0))
    mark_supported(s)
    assert not s.supported and any("no group" in g for g in s.gaps)


def test_the_spec_plan_method_is_the_module_function():
    s = spec()
    assert s.plan(Settings()).cost == build(s).cost


def test_the_kv_arithmetic_reads_a_nested_text_config():
    """A checkpoint directory keeps the text config under ``text_config``; the per-token layers are
    the full-attention ones wherever the list lives, or the cache is charged for every layer."""
    text = {"num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 64,
            "layer_types": ["full_attention", "linear_attention", "linear_attention",
                            "linear_attention"]}
    flat = ModelSpec(path=Path("x"), config=text)
    nested = ModelSpec(path=Path("x"), config={"text_config": text})
    assert flat.kv_layers() == nested.kv_layers() == 1
    assert flat.kv_bytes_per_token() == nested.kv_bytes_per_token()
    assert flat.kv_state_bytes() == nested.kv_state_bytes()


def test_plan_serializes_and_renders():
    p = build(spec(), Settings(memory_limit_gb=100))
    d = p.to_dict()
    assert d["fits"] and d["cost"]["total"] == p.cost["total"]
    assert str(p)                              # the human report exists; its shape is not a contract


# -- spec serialization ---------------------------------------------------------

def test_spec_round_trip_keeps_the_tensors_and_the_verdict():
    s = spec(notes=["config: a builder"], gaps=[])
    back = ModelSpec.from_dict(s.to_dict())
    assert back.tensors == s.tensors
    assert back.supported and back.resident_bytes == s.resident_bytes
    assert back.tokenizer is None              # described, not carried


def test_slice_round_trip():
    sl = Slice(name="n", target="t", ops=(("reorder", 0),), rows=3)
    assert Slice.from_dict(sl.to_dict()) == sl

# -- the chat template ----------------------------------------------------------

def test_a_tool_schema_renders_in_the_order_it_was_given():
    """jinja's own tojson sorts keys and escapes HTML; transformers' does neither, and the models
    are trained on the plain form -- a schema in the wrong order reads as a different prompt."""
    tok = Tokenizer(None, {"chat_template": "{{ tools[0] | tojson }}"})
    tool = {"type": "function",
            "function": {"name": "bash", "parameters": {"type": "object", "required": ["cmd"]}}}
    out = tok.render([{"role": "user", "content": "x"}], tools=[tool])
    assert out == '{"type": "function", "function": {"name": "bash", ' \
                  '"parameters": {"type": "object", "required": ["cmd"]}}}'
