import copy
import json
from types import SimpleNamespace

from flow.formats.gguf import config as gguf_config
from flow.formats.gguf import models as models_pkg
from flow.ggufgen import rows


def _fake_row_derivation():
    config = {"text_config": {
        "linear_key_head_dim": 3, "linear_num_key_heads": 2,
        "linear_value_head_dim": 5, "linear_num_value_heads": 4,
        "hc_lowrank": 7, "hc_count": 3,
    }}
    specs = [
        (".attn_qkv.weight", "ATTN_QKV", "QKV_GATE", 0, "linear_attn.in_proj_qkv.weight"),
        (".attn_gate.weight", "ATTN_GATE", "QKV_GATE", 1, "linear_attn.in_proj_z.weight"),
        (".ssm_beta.weight", "SSM_BETA", "BETA_ALPHA", 0, "linear_attn.in_proj_b.weight"),
        (".ssm_alpha.weight", "SSM_ALPHA", "BETA_ALPHA", 1, "linear_attn.in_proj_a.weight"),
        (".hc_attn_down.weight", "HC_DOWN", "HC_DOWN_INJECT", 0,
         "attn_hyper_connection.input_mix_weight_down.weight"),
        (".hc_attn_inject.weight", "HC_INJECT", "HC_DOWN_INJECT", 1,
         "attn_hyper_connection.block_inject_weight.weight"),
    ]
    original = {suffix: f"model.language_model.layers.0.{tail}" for suffix, _, _, _, tail in specs}
    mapped = {suffix: f"model.layers.0.{tail}" for suffix, _, _, _, tail in specs}

    def inventory(cfg):
        s = cfg["text_config"]
        key = s["linear_key_head_dim"] * s["linear_num_key_heads"]
        value = s["linear_value_head_dim"] * s["linear_num_value_heads"]
        shapes = {
            ".attn_qkv.weight": 2 * key + value,
            ".attn_gate.weight": value,
            ".ssm_beta.weight": s["linear_num_value_heads"],
            ".ssm_alpha.weight": s["linear_num_value_heads"],
            ".hc_attn_down.weight": s["hc_lowrank"],
            ".hc_attn_inject.weight": s["hc_count"],
        }
        return {"tensors": {original[suffix]: {"shape": [rows, 16]}
                            for suffix, rows in shapes.items()}}

    events = []
    for suffix, part, merged, idx, _ in specs:
        events.append({"kind": "filter", "name": original[suffix], "mapped": mapped[suffix],
                       "kept": True})
        events.append({"kind": "buffer", "name": mapped[suffix], "bid": 0,
                       "merged": merged, "idx": idx})
    writers = [
        ("conversion/qwen.py:460", "add_ssm_state_size"),
        ("conversion/qwen.py:461", "add_ssm_group_count"),
        ("conversion/qwen.py:462", "add_ssm_time_step_rank"),
        ("conversion/qwen.py:463", "add_ssm_inner_size"),
        ("conversion/qwen4exp.py:124", "add_hyper_connection_count"),
        ("conversion/qwen4exp.py:125", "add_hyper_connection_low_rank"),
    ]
    events += [{"kind": "writer", "location": location, "method": method}
               for location, method in writers]
    merges = [("QKV_GATE", ["ATTN_QKV", "ATTN_GATE"], True),
              ("BETA_ALPHA", ["SSM_BETA", "SSM_ALPHA"], True),
              ("HC_DOWN_INJECT", ["HC_DOWN", "HC_INJECT"], False)]
    tensor_names = {part: f"blk.{{bid}}.{suffix[1:].removesuffix('.weight')}"
                    for suffix, part, _, _, _ in specs}
    base = inventory(config)
    got = rows.derive_split_rows(events, config, base, merges, tensor_names, inventory,
                                 set(config["text_config"]))
    assert set(got) == {suffix for suffix, _, _, _, _ in specs}
    for suffix, expected in {
        ".attn_qkv.weight": 2 * 3 * 2 + 5 * 4,
        ".attn_gate.weight": 5 * 4,
        ".ssm_beta.weight": 4,
        ".ssm_alpha.weight": 4,
        ".hc_attn_down.weight": 7,
        ".hc_attn_inject.weight": 3,
    }.items():
        assert eval(got[suffix], {"__builtins__": {}}, {"c": config["text_config"]}) == expected

    perturbed = copy.deepcopy(config)
    perturbed["text_config"]["linear_key_head_dim"] *= 2
    expected = 2 * 6 * 2 + 5 * 4
    assert eval(got[".attn_qkv.weight"], {"__builtins__": {}},
                {"c": perturbed["text_config"]}) == expected
    return got


def test_shape_probes_derive_split_rows():
    _fake_row_derivation()


def test_config_overrides_are_applied_by_the_builder(monkeypatch):
    module = SimpleNamespace(CONFIG_OVERRIDES={"eos_token_id": "ple.eos_token_id"})
    monkeypatch.setattr(models_pkg, "get", lambda _arch: module)
    metadata = {"fakearch.ple.eos_token_id": 42, "tokenizer.ggml.tokens": [1, 2],
                "tokenizer.ggml.eos_token_id": 1}
    config = gguf_config.build("fakearch", metadata, SimpleNamespace(tensors={}))[0]
    assert config["eos_token_id"] == 42


def test_json_shard_table_uses_the_existing_interface(tmp_path):
    rule = {"target": "model.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.{shard}.weight",
            "layer": "ple.layers", "layer_index": 0, "parts": "split_ngram_parts", "axis": 0}
    (tmp_path / "fakearch.json").write_text(json.dumps(
        {"arch": "fakearch", "rules": {"SHARD_TABLE": {"per_layer_token_embd.weight": rule}}}))
    ns = models_pkg._load("fakearch", tmp_path)
    cuts = ns.shard_table("per_layer_token_embd.weight", (5, 4),
                          {"fakearch.ple.layers": [1]}, {"split_ngram_parts": 2})
    assert cuts == [
        ("model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight", 3),
        ("model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.weight", 2)]


def test_json_split_rows_use_the_existing_interface(tmp_path):
    (tmp_path / "fakearch.json").write_text(
        '{"arch":"fakearch","rules":{"SPLIT_ROWS":{".a.weight":"c[\\"x\\"] * 2"}}}')
    ns = models_pkg._load("fakearch", tmp_path)
    assert ns.split_rows(".a.weight", {"x": 3}) == 6
    assert ns.split_rows(".missing", {"x": 3}) == 0
