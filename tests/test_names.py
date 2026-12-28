"""The name map in both directions: two tensors joined into one landing, and one tensor cut into
two. The corpus has no architecture that does either, so these are built from the tables."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from flow.runtime import ops
from flow.formats.gguf import config as gguf_config
from flow.formats.gguf import names
from flow.formats.gguf.models import qwen35moe, qwen4exp
from flow.formats.gguf import models as models_pkg

# a gated-delta block small enough to do arithmetic on: 2*128*2 + 64*4 = 768 qkv rows, 256 gate
CONFIG = {"linear_key_head_dim": 128, "linear_num_key_heads": 2, "linear_value_head_dim": 64,
          "linear_num_value_heads": 4, "hc_lowrank": 8, "hc_count": 2}
STACKED = ("blk.0.attn_qkv_gate.weight", "blk.0.hc_attn_down_inject.weight")


@pytest.fixture(scope="module")
def stacked():
    _map, sliced, _source = names.build("qwen4exp", {}, STACKED, CONFIG)
    return sliced


def test_split_rows(stacked):
    assert [p.rows for p in stacked["blk.0.attn_qkv_gate.weight"]] == [768, 256]
    assert [p.rows for p in stacked["blk.0.hc_attn_down_inject.weight"]] == [8, 2]


def test_slices_land_under_their_own_names(stacked):
    qkv, gate = stacked["blk.0.attn_qkv_gate.weight"]
    assert qkv.name == "blk.0.attn_qkv.weight"
    assert qkv.target == "language_model.model.layers.0.linear_attn.in_proj_qkv.weight"
    assert gate.target.endswith("linear_attn.in_proj_z.weight")
    # a slice takes the ops its own name carries: the converter's v-side tiling, from the config.
    # the v-head dim is the value head dim (llama.cpp reorders v heads by head_v_dim)
    assert qkv.ops[-1] == ("reorder", 0, CONFIG["linear_value_head_dim"],
                           2 * CONFIG["linear_key_head_dim"] * 2, 2, 2)


def test_mtp_block_is_not_a_decoder_layer():
    """block_count counts the MTP/nextn block too; the decoder stack and layer_types stop before it,
    or the MTP transformer runs as a real layer and corrupts the hidden state."""
    metadata = {"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1,
                "qwen4exp.expert_shared_feed_forward_length": 512,
                "qwen4exp.ssm.inner_size": 512, "qwen4exp.ssm.state_size": 128,
                "qwen4exp.ssm.time_step_rank": 4,
                "qwen4exp.ple.layers": [2], "qwen4exp.ple.head_vocab_sizes": [10000000],
                "qwen4exp.attention.recurrent_layers": [True] * 41,
                "qwen4exp.embedding_length_per_layer_input": 128,
                "qwen4exp.ple.heads_per_ngram": 1, "qwen4exp.ple.ngram_size": 8,
                "qwen4exp.attention.compress_ratios": [4], "qwen4exp.rope.freq_base": 10000000,
                "qwen4exp.rope.dimension_sections": [16, 24, 24],
                "qwen4exp.rope.dimension_count": 64, "qwen4exp.attention.key_length": 128,
                "qwen4exp.ple.eos_token_id": 0, "tokenizer.ggml.tokens": 151000}
    config = gguf_config.build("qwen4exp", metadata, SimpleNamespace(tensors={}))[0]
    assert config["num_hidden_layers"] == 40
    assert len(config["layer_types"]) == 40
    # a file with no MTP block: block_count is the whole decoder stack
    assert qwen4exp._decoder_layers({"qwen4exp.block_count": 32}, "qwen4exp") == 32


def test_unstack_cuts_the_wire(stacked):
    wire = mx.arange(1024 * 4, dtype=mx.uint8).reshape(1024, 4)
    mapping, arrays, codecs = ops.unstack({"blk.0.attn_qkv_gate.weight": ("", ())},
                                          {"blk.0.attn_qkv_gate.weight": wire},
                                          {"blk.0.attn_qkv_gate.weight": "q8_0"}, stacked)
    assert "blk.0.attn_qkv_gate.weight" not in mapping and arrays      # the stack lands nowhere
    qkv, gate = arrays["blk.0.attn_qkv.weight"], arrays["blk.0.attn_gate.weight"]
    assert qkv.shape == (768, 4) and mx.array_equal(gate, wire[768:])  # rows, in order
    assert mapping["blk.0.attn_gate.weight"][0] == stacked["blk.0.attn_qkv_gate.weight"][1].target
    assert codecs["blk.0.attn_gate.weight"] == "q8_0"                  # the codec follows the bytes


def test_slices_must_cover_the_tensor():
    _map, sliced, _source = names.build("qwen4exp", {}, STACKED, CONFIG)
    sliced["blk.0.attn_qkv_gate.weight"] = sliced["blk.0.attn_qkv_gate.weight"][:1]
    with pytest.raises(ValueError, match="slices take"):
        ops.unstack({"blk.0.attn_qkv_gate.weight": ("", ())},
                    {"blk.0.attn_qkv_gate.weight": mx.zeros((1024, 4), mx.uint8)}, {}, sliced)

def test_json_rules_load_into_a_namespace(tmp_path):
    # a generated <arch>.json presents its rules as attributes, like a module would
    (tmp_path / "fakearch.json").write_text(
        '{"arch": "fakearch", "rules": {"NAME_MAP": {".a.weight": ".x.weight"}, '
        '"OPS": {".b.weight": ["minus_one"]}}}')
    ns = models_pkg._load("fakearch", tmp_path)
    assert ns.NAME_MAP == {".a.weight": ".x.weight"}
    assert ns.OPS == {".b.weight": ["minus_one"]}
    assert getattr(ns, "PREFIX", "") == ""          # absent attributes fall back at use sites


def test_json_custom_module_overrides_and_supplies(tmp_path, monkeypatch):
    # the declared custom module wins on shared attributes and supplies the callables JSON cannot hold
    (tmp_path / "fakearch.json").write_text(
        '{"arch": "fakearch", "custom": "fakearch_custom.py", "rules": {"NAME_MAP": {".a.weight": ".x.weight"}}}')
    custom = SimpleNamespace(NAME_MAP={".a.weight": ".custom.weight"},
                             split_rows=lambda _s, _c: 7, _private=1)
    monkeypatch.setattr(models_pkg.importlib, "import_module", lambda _name: custom)
    ns = models_pkg._load("fakearch", tmp_path)
    assert ns.NAME_MAP == {".a.weight": ".custom.weight"}   # custom overrides JSON
    assert ns.split_rows(".a.weight", {}) == 7               # callable carried by custom
    assert not hasattr(ns, "_private")                       # dunders/private skipped


def test_py_fallback_and_absent(tmp_path):
    # no JSON -> the hand-written .py; neither -> None. qwen4exp now carries a generated JSON (the
    # cutover), so the .py fallback is checked on qwen35moe, which has a .py and no JSON.
    assert models_pkg._load("qwen4exp", tmp_path) is None      # tmp_path has no qwen4exp.py
    assert models_pkg._load("qwen35moe") is qwen35moe          # the package dir's .py
    assert models_pkg._load("no_such_arch_xyz") is None


def test_the_rope_scaling_is_read_out_of_the_files_own_factors(tmp_path):
    """llama.cpp keeps a llama3 rope scaling only as a per-band factor tensor. The factor and the
    context it was computed at come out of that tensor; the recipe's constants are the defaults."""
    import struct

    from flow.formats.gguf.models import llama
    from flow.spec import TensorRef

    factors = [1.0] * 15 + [1.6513, 3.2923, 9.6667] + [32.0] * 14
    path = tmp_path / "rope.bin"
    path.write_bytes(struct.pack(f"<{len(factors)}f", *factors))
    ref = TensorRef(name="rope_freqs.weight", file=str(path), offset=0,
                    nbytes=4 * len(factors), shape=(len(factors),), dtype="float32")
    config = llama.fix_config({}, {"llama.rope.freq_base": 500000.0,
                                   "llama.rope.dimension_count": 64},
                              SimpleNamespace(tensors={"rope_freqs.weight": ref}))
    assert config["rope_scaling"]["factor"] == 32.0
    assert config["rope_scaling"]["original_max_position_embeddings"] == 8192
