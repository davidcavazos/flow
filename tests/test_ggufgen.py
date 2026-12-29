"""Phase 1: the error taxonomy, reporting, IR normalization, and the stub compiler."""

import pytest

from flow.ggufgen import ast_pass, check, compile as compiler, derive, emit
from flow.ggufgen import errors, ir, report


def test_every_category_formats():
    for cls in (errors.UnknownTorchOp, errors.UnknownWriterMethod, errors.UnresolvableBranch,
                errors.QuantOpaque, errors.HparamsMutation, errors.CrossModelTarget,
                errors.StreamedProducer, errors.MissingShape, errors.MissingFile,
                errors.DerivationAmbiguous, errors.ResidualRequired, errors.UnknownRuleError):
        e = cls("conversion/x.py:1", {"tensor": "blk.0.w"}, "do X")
        assert e.category != "GenError"
        assert "conversion/x.py:1" in str(e)
        assert e.to_dict()["category"] == e.category


def test_error_for_node_categorizes_and_catches_all():
    op = errors.error_for_node({"kind": "op", "location": "a.py:1", "context": {"op": "aten.cat"}})
    assert isinstance(op, errors.UnknownTorchOp)
    meta = errors.error_for_node({"kind": "meta", "location": "a.py:2", "context": {"method": "add_x"}})
    assert isinstance(meta, errors.UnknownWriterMethod)
    streamed = errors.error_for_node({"kind": "streamed", "location": "a.py:3", "context": {}})
    assert isinstance(streamed, errors.StreamedProducer)
    # the catch-all: an unknown IR kind still errors, never passes silently
    unknown = errors.error_for_node({"kind": "nonsense", "location": "a.py:4", "context": {}})
    assert isinstance(unknown, errors.UnknownRuleError)


def test_format_error_hides_the_node_and_shows_action():
    e = errors.UnknownRuleError("a.py:9", {"hf": "x", "node": {"kind": "rename"}}, "add an entry")
    text = report.format_error(e)
    assert "[UnknownRuleError] a.py:9" in text
    assert "hf: 'x'" in text
    assert "action: add an entry" in text
    assert "node" not in text


def test_derive_inverts_computed_write_to_derived_expression():
    # §6.2: the converter writes ssm.inner_size = linear_value_head_dim * linear_num_value_heads;
    # inverting (with linear_num_value_heads a KEYS lookup) gives linear_value_head_dim as
    # ssm.inner_size // ssm.time_step_rank. A direct-var write is not DERIVED (it is KEYS).
    events = [
        {"kind": "writer", "method": "add_ssm_time_step_rank", "args": [32], "kwargs": {},
         "location": "conversion/qwen.py:462"},
        {"kind": "writer", "method": "add_ssm_inner_size", "args": [1024], "kwargs": {},
         "location": "conversion/qwen.py:463"},
        {"kind": "writer", "method": "add_ple_layers", "args": [[1]], "kwargs": {},
         "location": "conversion/qwen4exp.py:145"},
    ]
    assert derive.derive(events) == {
        "linear_value_head_dim": '(m[f"{p}.ssm.inner_size"] // m[f"{p}.ssm.time_step_rank"])',
        # the list-shift: ple.layers = [i-1 for i in ple_layer_ids] -> ple_layer_ids = [x+1 for x in ...]
        "ple_layer_ids": '[x + 1 for x in m[f"{p}.ple.layers"]]'}


def test_derive_layer_types_from_recurrent_metadata():
    events = [{"kind": "writer", "method": "add_recurrent_layers", "args": [[True, False, False]],
               "kwargs": {}, "location": "conversion/qwen.py:470"}]
    config = {"text_config": {"layer_types": ["linear_attention", "full_attention"]}}
    got = derive.derive(events, config)
    metadata = {"qwen4exp.attention.recurrent_layers": [True, False, False],
                "qwen4exp.block_count": 3, "qwen4exp.nextn_predict_layers": 1}
    assert eval(got["layer_types"], {"__builtins__": {}},
                {"m": metadata, "p": "qwen4exp"}) == ["linear_attention", "full_attention"]


def test_derive_default_mrope_from_metadata():
    events = [
        {"kind": "writer", "method": "add_rope_dimension_sections", "location": "conversion/base.py:2084"},
        {"kind": "writer", "method": "add_rope_freq_base", "location": "conversion/base.py:2088"},
        {"kind": "writer", "method": "add_key_length", "location": "conversion/base.py:2132"},
        {"kind": "writer", "method": "add_rope_dimension_count", "location": "conversion/qwen.py:474"},
    ]
    config = {"text_config": {"rope_parameters": {
        "rope_type": "default", "mrope_interleaved": True, "mrope_section": [1, 1, 2]}}}
    got = derive.derive(events, config)
    metadata = {"qwen4exp.rope.freq_base": 10000000,
                "qwen4exp.rope.dimension_sections": [1, 1, 2, 0],
                "qwen4exp.rope.dimension_count": 8,
                "qwen4exp.attention.key_length": 32}
    assert eval(got["rope_parameters"], {"__builtins__": {}},
                {"m": metadata, "p": "qwen4exp"}) == {
                    "rope_type": "default", "rope_theta": 10000000,
                    "mrope_section": [1, 1, 2], "partial_rotary_factor": 0.25}


def test_derive_leaves_ambiguous_and_opaque_writes_alone():
    # a computed write whose other operand is not a known metadata key does not invert (ambiguous),
    # and an opaque expression (a list comp + concat) is skipped entirely
    events = [
        {"kind": "writer", "method": "add_ssm_inner_size", "args": [1024], "kwargs": {},
         "location": "conversion/qwen.py:463"},   # no KEYS write fired: other operand unknown
        {"kind": "writer", "method": "add_recurrent_layers", "args": [[True]], "kwargs": {},
         "location": "conversion/qwen.py:470"},  # opaque (ListComp + concat)
    ]
    assert derive.derive(events) == {}


def test_derive_shard_table_from_tree_shapes():
    events = [
        {"kind": "writer", "method": "add_ple_layers", "args": [[1]]},
        {"kind": "tensor", "name": "per_layer_token_embd.weight", "shape": [5, 4]},
    ]
    paths = {
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": [2, 4],
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.weight": [3, 4],
    }
    got = derive.shard_tables(events, paths, {"text_config": {"split_ngram_parts": 2}},
                              "language_model.")
    assert got == {"per_layer_token_embd.weight": {
        "target": "model.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.{shard}.weight",
        "layer": "ple.layers", "layer_index": 0, "parts": "split_ngram_parts", "axis": 0}}


def test_checkpoint_close_requires_a_rendered_terminal_marker():
    class Tokenizer:
        eos_token = "<end>"
        def apply_chat_template(self, *_args, **_kwargs):
            return "prefix<end>\n"
    assert derive.checkpoint_close(Tokenizer()) == "<end>"
    Tokenizer.apply_chat_template = lambda *_args, **_kwargs: "prefix"
    assert derive.checkpoint_close(Tokenizer()) is None


def test_derive_mtp_split_from_pop_order_and_drafter_shapes():
    events = [
        {"kind": "filter", "name": "mtp.fc_embedding.weight",
         "mapped": "model.layers.40.nextn_fc_embedding.weight", "kept": True},
        {"kind": "filter", "name": "mtp.fc_hidden.weight",
         "mapped": "model.layers.40.nextn_fc_hidden.weight", "kept": True},
        {"kind": "mtp_fc_pop", "key": "nextn_fc_embedding",
         "producer": {"bid": 40, "name": "model.layers.40.nextn_fc_hidden.weight"}},
        {"kind": "mtp_fc_pop", "key": "nextn_fc_hidden",
         "producer": {"bid": 40, "name": "model.layers.40.nextn_fc_hidden.weight"}},
        {"kind": "op", "op": "aten.cat.default",
         "inputs": [{"shape": [256, 128]}, {"shape": [256, 256]}, 1],
         "out": {"shape": [256, 384]},
         "producer": {"bid": 40, "name": "model.layers.40.nextn_fc_hidden.weight"}},
        {"kind": "tensor", "name": "blk.40.nextn.eh_proj.weight", "shape": [256, 384],
         "producer": {"bid": 40, "name": "model.layers.40.nextn_fc_hidden.weight"}},
    ]
    paths = {"fc_embedding.weight": [256, 128], "fc_hidden.weight": [256, 256]}
    assert derive.mtp_split(events, paths) == {
        "nextn.eh_proj.weight": {
            "targets": ["fc_embedding.weight", "fc_hidden.weight"], "axis": 1}}
    assert derive.mtp_split(events, {}) == {}


def test_derive_backed_paths_from_hash_reads_and_tree():
    events = [
        {"kind": "filter", "name": "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
         "mapped": "model.layers.1.ple.ple_embedding.layer_multipliers", "kept": True},
        {"kind": "backed", "name": "model.layers.1.ple.ple_embedding.layer_multipliers"},
    ]
    paths = {"language_model.model.layers.1.ple.ple_embedding.layer_multipliers": [3]}
    assert derive.backed(events, paths, "language_model.") == [
        "language_model.model.layers.1.ple.ple_embedding.layer_multipliers"]
    assert derive.backed(events, {}, "language_model.") == []


def test_derive_ple_eos_config_override():
    events = [{"kind": "writer", "method": "add_ple_eos_token_id",
               "location": "conversion/qwen4exp.py:149"}]
    assert derive.config_overrides(events) == {"eos_token_id": "ple.eos_token_id"}
    assert derive.config_overrides([]) == {}


def test_derive_prefix_reads_the_stripped_wrapper_segment():
    # the converter's filter_tensors strips the wrapper (model.language_model.X -> model.X); the
    # removed segment is flow's PREFIX. A repair that is not a single-segment removal (the MTP
    # filter chain) is skipped, not treated as a prefix.
    nodes = [
        {"kind": "repair", "location": "a.py:1", "context": {
            "hf": "model.language_model.embed_tokens.weight", "gguf": "model.embed_tokens.weight"}},
        {"kind": "repair", "location": "a.py:2", "context": {
            "hf": "model.language_model.layers.0.x.weight", "gguf": "model.layers.0.x.weight"}},
        {"kind": "repair", "location": "a.py:3", "context": {
            "hf": "mtp.fc_embedding.weight", "gguf": "model.layers.40.nextn_fc_embedding.weight"}},
    ]
    assert derive.derive_prefix(nodes) == "language_model."
    # inconsistent wrapper segments -> not a clean prefix
    bad = nodes[:2] + [{"kind": "repair", "location": "a.py:4", "context": {
        "hf": "model.other.layers.0.x.weight", "gguf": "model.layers.0.x.weight"}}]
    assert derive.derive_prefix(bad) is None


def test_ast_pass_links_qwen4exp_writers_to_hparams():
    index = ast_pass.index_add_x()
    # qwen4exp's set_gguf_parameters: add_hyper_connection_count(hp["hc_count"]) and friends
    hit = ast_pass.lookup(index, "conversion/qwen4exp.py:124")
    assert hit and hit["method"] == "add_hyper_connection_count"
    assert hit["hparams"] == ["hc_count"]
    arms = ast_pass.index_match_arms()
    # name-rule string literals are indexed (qwen.py:122 tests "mlp.experts.down_proj.weight")
    assert any("mlp.experts.down_proj.weight" in pats for pats in arms.values())


def test_to_ir_meta_carries_hparams_and_skips_primitives():
    events = [
        # a primitive write is internal delegation -> no node
        {"kind": "writer", "method": "add_key_value", "args": ["k", 1], "kwargs": {}, "location": "a.py:1"},
        # a high-level write whose location the AST cannot resolve -> meta with empty hparams
        {"kind": "writer", "method": "add_block_count", "args": [40], "kwargs": {}, "location": "a.py:1"},
    ]
    nodes = [n for n in ir.to_ir(events) if n["kind"] == "meta"]
    assert len(nodes) == 1
    assert nodes[0]["context"]["method"] == "add_block_count"
    assert nodes[0]["context"]["hparams"] == []


def test_to_ir_classifies_events():
    events = [
        {"kind": "writer", "method": "add_block_count", "args": [40], "kwargs": {}, "location": "a.py:1"},
        # a filter rename is a wrapper/suffix repair (flow-side PREFIX), not a NAME_MAP rename
        {"kind": "filter", "name": "model.language_model.embed.weight", "mapped": "model.embed.weight", "kept": True, "location": "a.py:2"},
        {"kind": "filter", "name": "model.embed.unchanged", "mapped": "model.embed.unchanged", "kept": True, "location": "a.py:3"},
        {"kind": "filter", "name": "model.visual.w", "mapped": None, "kept": False, "location": "a.py:4"},
        # the HF -> GGUF rename comes from the tensor event's producer source -> output
        {"kind": "tensor", "name": "blk.0.hc_attn_norm.weight", "producer": {"producer": "modify_tensors", "name": "model.layers.0.attn_hyper_connection.hc_norm.weight"}, "location": "a.py:5"},
        {"kind": "op", "op": "aten.arange.default", "inputs": [], "out": {}, "location": "a.py:6"},
        {"kind": "op", "op": "aten.cat.default", "inputs": [{"shape": [2, 2]}], "out": {"shape": [4, 2]}, "location": "a.py:7"},
        {"kind": "op", "op": "aten.slice.Tensor", "inputs": [{"shape": [4, 2]}, 0, 2], "out": {"shape": [2, 2]}, "location": "a.py:8"},
        {"kind": "op", "op": "aten.exp.default", "inputs": [], "out": {}, "location": "a.py:9"},
    ]
    kinds = [n["kind"] for n in ir.to_ir(events)]
    # arange dropped, unchanged filter emits nothing; filter rename -> repair, tensor -> rename
    assert kinds == ["meta", "repair", "skip", "rename", "fuse", "split", "op"]


def test_suffix_split_matches_names_build():
    assert compiler.suffix("blk.3.hc_attn_norm.weight") == ".hc_attn_norm.weight"
    assert compiler.suffix("output_hc_norm.weight") == "output_hc_norm.weight"


def test_compile_add_one_emits_minus_one():
    # the converter writes a zero-centred norm as 1 + w; flow undoes it with OPS minus_one
    node = {"kind": "op", "location": "a.py:1", "context": {
        "op": "aten.add.Tensor", "inputs": [{"shape": [1024]}, 1], "output": "blk.0.hc_attn_norm.weight"}}
    compiled, failed = compiler.compile_ir([node], collect_errors=True)
    assert failed == []
    assert compiled == [{"OPS": {".hc_attn_norm.weight": ("minus_one",)}}]


def test_compile_add_other_constant_still_errors():
    # only +1 is a known norm offset; any other constant has no vocabulary entry yet
    node = {"kind": "op", "location": "a.py:1", "context": {
        "op": "aten.add.Tensor", "inputs": [{"shape": [1024]}, 2], "output": "blk.0.w"}}
    _, failed = compiler.compile_ir([node], collect_errors=True)
    assert [e.category for e in failed] == ["UnknownTorchOp"]


def test_compile_neg_exp_emits_log_negate():
    # -exp(x) -- an exp and a neg at one site -- is the gate stored as -exp(A_log); flow
    # recovers it with log(-v). Both ops of the chain emit; the OPS dict dedupes.
    nodes = [{"kind": "op", "location": "conversion/qwen.py:478", "context": {
        "op": op, "inputs": [], "out": {"shape": [32]},
        "producer": {"name": "model.layers.0.linear_attn.A_log"}, "output": "blk.0.ssm_a"}}
        for op in ("aten.exp.default", "aten.neg.default")]
    compiled, failed = compiler.compile_ir(nodes, collect_errors=True)
    assert failed == []
    assert compiled == [{"OPS": {".ssm_a": ("log_negate",)}}] * 2


def test_compile_lone_exp_has_no_entry():
    # an exp without a paired neg at its site is not the -exp chain
    node = {"kind": "op", "location": "a.py:1", "context": {
        "op": "aten.exp.default", "inputs": [], "out": {"shape": [32]},
        "producer": {"name": "model.layers.0.linear_attn.A_log"}, "output": "blk.0.ssm_a"}}
    _, failed = compiler.compile_ir([node], collect_errors=True)
    assert [e.category for e in failed] == ["UnknownTorchOp"]


def test_compile_squeeze_2d_emits_reshape_last():
    # a 2D squeeze is a conv kernel; mlx wants the trailing dim back (a view)
    node = {"kind": "op", "location": "conversion/qwen.py:482", "context": {
        "op": "aten.squeeze.default", "inputs": [], "out": {"shape": [2048, 4]},
        "producer": {"name": "model.layers.0.linear_attn.conv1d.weight"},
        "output": "blk.0.ssm_conv1d.weight"}}
    compiled, failed = compiler.compile_ir([node], collect_errors=True)
    assert failed == []
    assert compiled == [{"OPS": {".ssm_conv1d.weight": ("reshape_last",)}}]


def test_compile_squeeze_1d_has_no_entry():
    # a 1D squeeze (a bias) is not a conv kernel
    node = {"kind": "op", "location": "a.py:1", "context": {
        "op": "aten.squeeze.default", "inputs": [], "out": {"shape": [32]},
        "producer": {"name": "model.layers.0.linear_attn.dt_bias"}, "output": "blk.0.ssm_dt.bias"}}
    _, failed = compiler.compile_ir([node], collect_errors=True)
    assert [e.category for e in failed] == ["UnknownTorchOp"]


def test_compile_rename_emits_name_and_root_maps():
    layer = {"kind": "rename", "location": "a.py:1", "context": {
        "hf": "model.layers.0.attn_hyper_connection.hc_norm.weight", "gguf": "blk.0.hc_attn_norm.weight"}}
    root = {"kind": "rename", "location": "a.py:2", "context": {
        "hf": "model.hyper_connection_mixer.hc_norm.weight", "gguf": "output_hc_norm.weight"}}
    compiled, failed = compiler.compile_ir([layer, root], collect_errors=True)
    assert failed == []
    assert compiled == [
        {"NAME_MAP": {".hc_attn_norm.weight": ".attn_hyper_connection.hc_norm.weight"}},
        {"ROOT_MAP": {"output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight"}},
    ]


def test_custom_stub_is_a_safe_all_comment_module():
    # the stub lists the flow-side symbols as comments and the error breakdown in the docstring;
    # nothing is defined, so loading it falls back at every use site (no silent override)
    text = emit.custom_stub("qwen4exp", {"categories": {"UnknownTorchOp": 1477},
                                         "ops": {"aten.reshape.default": 480}})
    assert "UnknownTorchOp: 1477" in text
    assert "aten.reshape.default=480" in text
    assert "# REORDER = {...}" in text
    assert "# def split_rows(suffix, config): ..." in text
    ns = {}
    exec(compile(text, "<stub>", "exec"), ns)
    assert not [k for k in ns if not k.startswith("__")]   # only the docstring: safe to load


def test_report_summary_dict_groups_errors():
    e = errors.UnknownTorchOp("a.py:1", {"op": "aten.cat.default", "node": {
        "kind": "op", "context": {"op": "aten.cat.default"}}}, "x")
    summary = report.summary_dict([e])
    assert summary["categories"] == {"UnknownTorchOp": 1}
    assert summary["ops"] == {"aten.cat.default": 1}


def test_to_ir_buffer_event():
    # a merge half modify_tensors buffered becomes a buffer node (the SPLIT entry's input)
    events = [{"kind": "buffer", "name": "model.layers.0.linear_attn.in_proj_qkv.weight",
               "bid": 0, "merged": "ATTN_QKV_GATE", "idx": 0, "location": "a.py:1"}]
    nodes = ir.to_ir(events)
    assert [n["kind"] for n in nodes] == ["buffer"]
    assert nodes[0]["context"]["idx"] == 0


_SPLITS = {"merges": [("ATTN_QKV_GATE", ["ATTN_QKV", "ATTN_GATE"], True)],
           "tensor_names": {"ATTN_QKV_GATE": "blk.{bid}.attn_qkv_gate",
                            "ATTN_QKV": "blk.{bid}.attn_qkv",
                            "ATTN_GATE": "blk.{bid}.attn_gate"}}


def _split_nodes():
    """One merge: both halves buffered, the merged rename, and the merge cat."""
    buffers = [{"kind": "buffer", "location": "a.py:1", "context": {
        "name": hf, "bid": 0, "merged": "ATTN_QKV_GATE", "idx": i}}
        for i, hf in enumerate(["model.layers.0.linear_attn.in_proj_qkv.weight",
                                "model.layers.0.linear_attn.in_proj_z.weight"])]
    rename = {"kind": "rename", "location": "a.py:2", "context": {
        "hf": "model.layers.0.linear_attn.in_proj_z.weight", "gguf": "blk.0.attn_qkv_gate.weight"}}
    fuse = {"kind": "fuse", "location": "a.py:3", "context": {
        "op": "aten.cat.default", "inputs": [], "output": "blk.0.attn_qkv_gate.weight"}}
    return buffers + [rename, fuse]


def test_compile_fuse_split_emits_split_and_landing_rows():
    # the merge cat -> SPLIT (parts order) + the landings' NAME_MAP rows (buffered HF sources);
    # the merged tensor's own rename is superseded
    compiled, failed = compiler.compile_ir(_split_nodes(), collect_errors=True, **_SPLITS)
    assert failed == []
    assert compiled == [{
        "SPLIT": {".attn_qkv_gate.weight": [".attn_qkv.weight", ".attn_gate.weight"]},
        "NAME_MAP": {".attn_qkv.weight": ".linear_attn.in_proj_qkv.weight",
                     ".attn_gate.weight": ".linear_attn.in_proj_z.weight"}}]


def test_compile_fuse_emits_fused_and_consumes_slices():
    # one HF source feeding two GGUF outputs: the converter split it, flow's FUSED stacks it back.
    # the renames still emit NAME_MAP rows; the slices and the contiguous halves are fuse mechanics,
    # consumed without error.
    src = "model.layers.0.self_attn.indexer.index_qk_proj.weight"
    nodes = [
        {"kind": "rename", "location": "a.py:1", "context": {"hf": src, "gguf": "blk.0.indexer.q_proj.weight"}},
        {"kind": "rename", "location": "a.py:2", "context": {"hf": src, "gguf": "blk.0.indexer.k_proj.weight"}},
        {"kind": "split", "location": "a.py:3", "context": {
            "op": "aten.slice.Tensor", "inputs": [], "slice": [0, 512], "producer": {"name": src}}},
        {"kind": "split", "location": "a.py:4", "context": {
            "op": "aten.slice.Tensor", "inputs": [], "slice": [512, 99], "producer": {"name": src}}},
        {"kind": "op", "location": "a.py:5", "context": {
            "op": "aten.contiguous.default", "inputs": [], "producer": {"name": src}}},
    ]
    compiled, failed = compiler.compile_ir(nodes, collect_errors=True)
    assert failed == []
    assert {"FUSED": {".self_attn.indexer.index_qk_proj.weight":
                      [".indexer.q_proj.weight", ".indexer.k_proj.weight"]}} in compiled
    assert {"NAME_MAP": {".indexer.q_proj.weight": ".self_attn.indexer.index_qk_proj.weight"}} in compiled


def test_compile_routed_expert_lands_on_switch_mlp_not_fused():
    # the one source flow does not fuse: the converter's expert split (gate_up_proj -> gate/up) lands
    # on the tree's switch_mlp projections with .weight -- not HF's fused experts name, which groups
    # as "fused" (no projection) and is unstreamable. The source stays a fuse source (its slice and
    # contiguous are mechanics, consumed), but leaves the FUSED table.
    gate_up = "model.layers.0.mlp.experts.gate_up_proj"
    down = "model.layers.0.mlp.experts.down_proj"
    nodes = [
        {"kind": "rename", "location": "a.py:1", "context": {"hf": gate_up, "gguf": "blk.0.ffn_gate_exps.weight"}},
        {"kind": "rename", "location": "a.py:2", "context": {"hf": gate_up, "gguf": "blk.0.ffn_up_exps.weight"}},
        {"kind": "rename", "location": "a.py:3", "context": {"hf": down, "gguf": "blk.0.ffn_down_exps.weight"}},
        {"kind": "split", "location": "a.py:4", "context": {
            "op": "aten.slice.Tensor", "inputs": [], "slice": [0, 512], "producer": {"name": gate_up}}},
        {"kind": "op", "location": "a.py:5", "context": {
            "op": "aten.contiguous.default", "inputs": [], "producer": {"name": gate_up}}},
    ]
    compiled, failed = compiler.compile_ir(nodes, collect_errors=True)
    assert failed == []
    assert not any("FUSED" in c for c in compiled)   # the expert is not a fused landing
    assert {"NAME_MAP": {".ffn_gate_exps.weight": ".mlp.switch_mlp.gate_proj.weight"}} in compiled
    assert {"NAME_MAP": {".ffn_up_exps.weight": ".mlp.switch_mlp.up_proj.weight"}} in compiled
    assert {"NAME_MAP": {".ffn_down_exps.weight": ".mlp.switch_mlp.down_proj.weight"}} in compiled


def test_compile_shared_expert_keeps_hf_name():
    # a shared expert is not routed: it keeps the HF name (with .weight), no switch_mlp rewrite
    node = {"kind": "rename", "location": "a.py:1", "context": {
        "hf": "model.layers.0.mlp.shared_expert.gate_proj.weight", "gguf": "blk.0.ffn_gate_shexp.weight"}}
    compiled, failed = compiler.compile_ir([node], collect_errors=True)
    assert failed == []
    assert compiled == [{"NAME_MAP": {".ffn_gate_shexp.weight": ".mlp.shared_expert.gate_proj.weight"}}]


def test_compile_mtp_special_derives_from_filter_and_rename_chain():
    # a nextn tensor becomes MTP_SPECIAL (drafter path = the head name minus "mtp."), not NAME_MAP:
    # the repair node (filter: head -> intermediate) and the rename node (intermediate -> GGUF) chain
    # recovers the head name, and the converter's +1 rides as minus_one. The nextn renames emit no
    # NAME_MAP row (mtp.fill looks MTP_SPECIAL up by the blk.{n}-stripped base).
    nodes = [
        {"kind": "repair", "location": "a.py:1", "context": {
            "hf": "mtp.pre_fc_norm_embedding.weight", "gguf": "model.layers.40.enorm.weight"}},
        {"kind": "op", "location": "a.py:2", "context": {
            "op": "aten.add.Tensor", "inputs": [{"shape": [256]}, 1],
            "producer": {"name": "model.layers.40.enorm.weight"},
            "output": "blk.40.nextn.enorm.weight"}},
        {"kind": "rename", "location": "a.py:3", "context": {
            "hf": "model.layers.40.enorm.weight", "gguf": "blk.40.nextn.enorm.weight"}},
        {"kind": "repair", "location": "a.py:4", "context": {
            "hf": "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            "gguf": "model.layers.40.nextn_hc_head.input_mix_weight_down.weight"}},
        {"kind": "rename", "location": "a.py:5", "context": {
            "hf": "model.layers.40.nextn_hc_head.input_mix_weight_down.weight",
            "gguf": "blk.40.nextn.hc_head_down.weight"}},
    ]
    compiled, failed = compiler.compile_ir(nodes, collect_errors=True)
    assert failed == []
    assert {"MTP_SPECIAL": {
        "nextn.enorm.weight": ("pre_fc_norm_embedding.weight", ("minus_one",)),
        "nextn.hc_head_down.weight": ("hyper_connection_mixer.input_mix_weight_down.weight", None),
    }} in compiled
    assert not any("NAME_MAP" in c for c in compiled)   # the nextn renames are superseded


_REORDER_CFG = {"linear_value_head_dim": 32, "linear_key_head_dim": 32}
_REORDER_NAMES = {"ATTN_QKV_GATE": "blk.{bid}.attn_qkv_gate", "ATTN_QKV": "blk.{bid}.attn_qkv",
                  "ATTN_GATE": "blk.{bid}.attn_gate"}
_REORDER_MERGES = [("ATTN_QKV_GATE", ["ATTN_QKV", "ATTN_GATE"], True)]


def _reorder_ops(src, shape, perm):
    """the _reorder_v_heads mechanism: reshape to [k, r, hd, ..], swap, contiguous, reshape back."""
    return [
        {"kind": "op", "location": "qwen.py:584", "context": {
            "op": "aten.reshape.default", "inputs": [], "out": {"shape": shape}, "producer": {"name": src}}},
        {"kind": "op", "location": "qwen.py:587", "context": {
            "op": "aten.permute.default", "inputs": [{"shape": shape}, perm],
            "out": {"shape": perm and [perm[0]] + shape[1:] or []}, "producer": {"name": src}}},
        {"kind": "op", "location": "qwen.py:587", "context": {
            "op": "aten.contiguous.default", "inputs": [], "out": {"shape": shape}, "producer": {"name": src}}},
        {"kind": "op", "location": "qwen.py:587", "context": {
            "op": "aten.reshape.default", "inputs": [], "out": {"shape": [1024, 256]}, "producer": {"name": src}}},
    ]


def test_compile_reorder_merge_landing_emits_spec():
    # a merge half's reorder keys on its part's landing; hd takes the config's "vhd" form
    src = "model.layers.0.linear_attn.in_proj_z.weight"
    nodes = ([{"kind": "buffer", "location": "a.py:1", "context": {
        "name": src, "bid": 0, "merged": "ATTN_QKV_GATE", "idx": 1}}]
        + _reorder_ops(src, [16, 2, 32, 256], [1, 0, 2, 3]))
    compiled, failed = compiler.compile_ir(nodes, collect_errors=True, merges=_REORDER_MERGES,
                                           tensor_names=_REORDER_NAMES, config=_REORDER_CFG)
    assert failed == []
    assert {"REORDER": {".attn_gate.weight": (0, "vhd", 0)}} in compiled


def test_compile_reorder_front_takes_2kd_form():
    # the reordered region is a tail slice: front = its row offset == 2 * key_head_dim * k -> "2kd"
    src = "model.layers.0.linear_attn.in_proj_qkv.weight"
    slices = [{"kind": "split", "location": "qwen.py:70%d" % i, "context": {
        "op": "aten.slice.Tensor", "slice": sc, "producer": {"name": src}}}
        for i, sc in enumerate([[0, 0, 512], [0, 512, 1024], [0, 1024, 9223372036854775807]])]
    nodes = ([{"kind": "buffer", "location": "a.py:1", "context": {
        "name": src, "bid": 0, "merged": "ATTN_QKV_GATE", "idx": 0}}]
        + slices + _reorder_ops(src, [16, 2, 32, 256], [1, 0, 2, 3]))
    compiled, failed = compiler.compile_ir(nodes, collect_errors=True, merges=_REORDER_MERGES,
                                           tensor_names=_REORDER_NAMES, config=_REORDER_CFG)
    assert failed == []
    assert {"REORDER": {".attn_qkv.weight": (0, "vhd", "2kd")}} in compiled


def test_compile_reorder_rejoin_cat_is_mechanics():
    # the cat that rejoins the reordered regions is reorder mechanics (REORDER carries the rule),
    # consumed without error -- unless it is a merge cat, which SPLIT handles
    src = "model.layers.0.linear_attn.in_proj_qkv.weight"
    nodes = ([{"kind": "buffer", "location": "a.py:1", "context": {
        "name": src, "bid": 0, "merged": "ATTN_QKV_GATE", "idx": 0}}]
        + _reorder_ops(src, [16, 2, 32, 256], [1, 0, 2, 3])
        + [{"kind": "fuse", "location": "qwen.py:705", "context": {
            "op": "aten.cat.default", "inputs": [], "output": None, "producer": {"name": src}}}])
    compiled, failed = compiler.compile_ir(nodes, collect_errors=True, merges=_REORDER_MERGES,
                                           tensor_names=_REORDER_NAMES, config=_REORDER_CFG)
    assert failed == []
    # no slices here, so front is 0; the point is the rejoin cat is consumed, not that it errors
    assert {"REORDER": {".attn_qkv.weight": (0, "vhd", 0)}} in compiled


def test_compile_non_merge_fuse_still_errors():
    # a reorder cat (no merge match) has no vocabulary entry yet
    fuse = {"kind": "fuse", "location": "a.py:1", "context": {
        "op": "aten.cat.default", "inputs": [], "output": "blk.0.ssm_conv1d.weight"}}
    _, failed = compiler.compile_ir([fuse], collect_errors=True, **_SPLITS)
    assert [e.category for e in failed] == ["UnknownTorchOp"]


def test_compile_merge_missing_a_half_errors():
    # only one buffered half: the trace lost a source, not a rule
    nodes = [_split_nodes()[0], _split_nodes()[3]]
    _, failed = compiler.compile_ir(nodes, collect_errors=True, **_SPLITS)
    assert [e.category for e in failed] == ["GenError"]


def test_check_norm_and_diff_against_ground_truth():
    # JSON turns tuples into lists; the diff compares sequences by content
    assert check._norm(["minus_one"]) == check._norm(("minus_one",))
    # a NAME_MAP row that is in qwen4exp.py matches; an absent category reports nothing
    result = check.diff("qwen4exp", {"NAME_MAP": {".ple_key.weight": ".ple.key_proj.weight"}})
    assert result["NAME_MAP"]["match"] == 1
    assert result["NAME_MAP"]["mismatch"] == {}
    assert "ROOT_MAP" not in result or result["ROOT_MAP"]["gen_total"] == 0


def test_compile_meta_emits_keys():
    # a writer method built from one hparam, whose GGUF key the AST resolves -> KEYS
    node = {"kind": "meta", "location": "conversion/qwen4exp.py:124", "context": {
        "method": "add_hyper_connection_count", "args": [4], "kwargs": {}, "hparams": ["hc_count"]}}
    compiled, failed = compiler.compile_ir([node], collect_errors=True)
    assert failed == []
    assert compiled == [{"KEYS": {"hc_count": "hyper_connection.count"}}]


def test_compile_meta_without_a_single_hparam_still_errors():
    # a computed value (no direct hparam) has no KEYS entry yet
    node = {"kind": "meta", "location": "conversion/qwen4exp.py:134", "context": {
        "method": "add_attention_compress_ratios", "args": [[0]], "kwargs": {}, "hparams": []}}
    _, failed = compiler.compile_ir([node], collect_errors=True)
    assert [e.category for e in failed] == ["UnknownWriterMethod"]


def test_compile_stub_fails_fast_and_collects():
    nodes = ir.to_ir([
        {"kind": "writer", "method": "add_block_count", "args": [40], "kwargs": {}, "location": "a.py:1"},
        {"kind": "filter", "name": "model.visual.w", "mapped": None, "kept": False, "location": "a.py:2"},
        {"kind": "op", "op": "aten.cat.default", "inputs": [], "out": {}, "location": "a.py:3"},
    ])
    # fail-fast: the first non-skip node raises
    with pytest.raises(errors.UnknownWriterMethod):
        compiler.compile_ir(nodes)
    # collect: skip never errors, the rest do
    compiled, failed = compiler.compile_ir(nodes, collect_errors=True)
    assert compiled == []
    assert [e.category for e in failed] == ["UnknownWriterMethod", "UnknownTorchOp"]