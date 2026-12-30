import dataclasses
import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from flow.formats.gguf import models
from flow.ggufgen import derive, tree
from flow.ggufgen.errors import ResidualRequired
from flow.runtime import ops


def _ple_metadata(sizes=(521, 523, 541, 547), offsets=(0, 521, 1044, 1585)):
    return {
        "a.ple.layers": [0],
        "a.ple.ngram_size": 3,
        "a.ple.heads_per_ngram": 2,
        "a.ple.head_vocab_sizes": list(sizes),
        "a.ple.head_offsets": list(offsets),
        "a.embedding_length_per_layer_input": 2,
    }


def test_structured_ple_rules_validate_and_compose():
    metadata = _ple_metadata()
    assert models._structured_derived({"kind": "prime_base", "optional": True})(metadata, "a") == 521
    assert models._structured_derived({"kind": "ple_embed_dim", "optional": True})(metadata, "a") == 8

    small = _ple_metadata(sizes=(2, 3, 5, 7), offsets=(0, 2, 5, 10))
    assert models._structured_derived({"kind": "prime_base"})(small, "a") == 2

    bad = _ple_metadata(sizes=(521, 524, 541, 547), offsets=(0, 521, 1045, 1586))
    with pytest.raises(models.DerivedRuleError, match="consecutive prime"):
        models._structured_derived({"kind": "prime_base"})(bad, "a")


def test_first_nonzero_rejects_an_unrecoverable_ratio():
    rule = models._structured_derived({"kind": "first_nonzero", "suffix": "attention.compress_ratios"})
    assert rule({"a.attention.compress_ratios": [0, 4, 0]}, "a") == 4
    with pytest.raises(models.DerivedRuleError, match="all zero"):
        rule({"a.attention.compress_ratios": [0, 0]}, "a")
    with pytest.raises(models.DerivedRuleError, match="inconsistent"):
        rule({"a.attention.compress_ratios": [0, 4, 8]}, "a")


def test_tree_defaults_require_validation_not_just_a_dataclass_value():
    @dataclasses.dataclass
    class Config:
        indexer_kv_heads: int = 1
        output_gate_type: str = "sigmoid"

        def __post_init__(self):
            if self.indexer_kv_heads != 1:
                raise ValueError("one KV head is required")

        @classmethod
        def from_dict(cls, params):
            return cls(**params)

        def to_dict(self):
            return dict(vars(self))

    assert tree._invariant_defaults(Config()) == {"indexer_kv_heads": 1}


def test_engine_defaults_are_architecture_specific():
    defaults = derive.engine_defaults({"model_type": "qwen4_moe"})
    assert defaults["output_gate_type"] == "sigmoid"
    assert defaults["split_ngram_parts"] == 512
    assert defaults["rope_parameters"] == {
        "rope_type": "default", "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}
    assert derive.engine_defaults({"model_type": "llama"}) == {}


def test_explicit_values_override_engine_defaults(monkeypatch):
    from flow.formats.gguf import config as gguf_config

    module = SimpleNamespace(
        KEYS={"output_gate_type": "output_gate_type", "split_ngram_parts": "split_ngram_parts"},
        DEFAULTS=derive.engine_defaults({"model_type": "qwen4_moe"}),
        DERIVED={"rope_parameters": lambda m, p: {"rope_type": "yarn", "rope_theta": 123.0}},
    )
    monkeypatch.setattr(models, "get", lambda _arch: module)
    metadata = {"fakearch.output_gate_type": "silu", "fakearch.split_ngram_parts": 7,
                "tokenizer.ggml.tokens": [1]}
    config, _source, gaps = gguf_config.build(
        "fakearch", metadata, SimpleNamespace(tensors={}))
    assert not gaps
    assert config["output_gate_type"] == "silu"
    assert config["split_ngram_parts"] == 7
    assert config["rope_parameters"]["rope_type"] == "yarn"
    assert config["rope_parameters"]["rope_theta"] == 123.0
    assert config["rope_parameters"]["partial_rotary_factor"] == 0.25
    assert config["rope_parameters"]["mrope_section"] == [11, 11, 10]


def test_tree_derived_rules_are_conditional_on_tree_and_writes():
    events = [
        {"kind": "writer", "method": "add_expert_shared_feed_forward_length"},
        {"kind": "writer", "method": "add_attention_compress_ratios"},
    ]
    paths = {"language_model.model.layers.0.mlp.shared_expert.gate_proj.weight": [1, 32]}
    got = derive.tree_derived(events, {"text_config": {}}, paths)
    assert got["intermediate_size"] == {
        "kind": "metadata", "suffix": "expert_shared_feed_forward_length"}
    assert got["indexer_compress_ratio"]["kind"] == "first_nonzero"
    assert "ple_embed_dim" not in got


def test_flat_row_normalization_handles_dense_and_packed_codecs():
    class OneOutput(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = mx.zeros((1, 32))

    model = OneOutput()
    dense = {"weight": mx.arange(32)}
    ops.normalize_rows(model, dense, {})
    assert dense["weight"].shape == (1, 32)

    packed = {"weight": mx.zeros((ops.bytes_per_row("q8_0", 32),), dtype=mx.uint8)}
    ops.normalize_rows(model, packed, {"weight": "q8_0"})
    assert packed["weight"].shape == (1, ops.bytes_per_row("q8_0", 32))

    with pytest.raises(ValueError, match="does not match"):
        ops.normalize_rows(model, {"weight": mx.zeros(31)}, {})


def test_config_reports_an_unrecoverable_structured_rule(monkeypatch):
    from flow.formats.gguf import config as gguf_config

    module = SimpleNamespace(DERIVED={
        "indexer_compress_ratio": models._structured_derived({
            "kind": "first_nonzero", "suffix": "attention.compress_ratios"})})
    monkeypatch.setattr(models, "get", lambda _arch: module)
    metadata = {"fakearch.attention.compress_ratios": [0, 0],
                "tokenizer.ggml.tokens": [1]}
    config, _source, gaps = gguf_config.build(
        "fakearch", metadata, SimpleNamespace(tensors={}))
    assert "indexer_compress_ratio" not in config
    assert any("all zero" in gap for gap in gaps)


def test_json_residual_requires_a_custom_fallback(tmp_path, monkeypatch):
    path = tmp_path / "fakearch.json"
    path.write_text(json.dumps({
        "arch": "fakearch", "rules": {},
        "residuals": [{"context": {"rule": "DERIVED", "key": "x"}}],
    }))
    with pytest.raises(ResidualRequired):
        models._load("fakearch", tmp_path)

    path.write_text(json.dumps({
        "arch": "fakearch", "rules": {}, "custom": "fakearch_custom.py",
        "residuals": [{"context": {"rule": "DERIVED", "key": "x"}}],
    }))
    custom = SimpleNamespace(DERIVED={"x": lambda m, p: 1})
    monkeypatch.setattr(models.importlib, "import_module", lambda _name: custom)
    namespace = models._load("fakearch", tmp_path)
    assert namespace.DERIVED["x"]({}, "fakearch") == 1
