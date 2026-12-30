"""§6.2: the symbolic inversion -- turn the converter's computed metadata writes into ``DERIVED``
expressions (a config key as arithmetic over the metadata).

The converter writes ``metadata = f(hparams)``; flow wants ``config_key = g(metadata)``. The hparam
name *is* the config key, so inverting a write gives the derivation. Only the clean arithmetic
inverts: a single binary op whose other operand is a known metadata key (a ``KEYS`` lookup) or a
constant. Other list/dict expressions stay curated except for two closed-form compositions:
recurrent layer labels and default interleaved rope metadata.

The writer events that fired (the trace) pick the writes; the AST gives each write's expression and
metadata suffix; ``KEYS`` (the direct-var writes) give the hparam -> metadata map the inversion
reads the other operand from.
"""

import re

try:  # package context (tests); the worker imports these as top-level modules
    from . import ast_pass
except ImportError:
    import ast_pass

# the writer primitives every add_X delegates to -- not semantic writes, and not in the AST index
_PRIMITIVES = frozenset({
    "add_key_value", "add_string", "add_array", "add_bool", "add_tensor_info",
    "add_uint8", "add_uint16", "add_uint32", "add_uint64",
    "add_int8", "add_int16", "add_int32", "add_int64", "add_float32", "add_float64",
})

_OP = {"Mult": "*", "Sub": "-", "Add": "+", "Div": "/", "FloorDiv": "//"}


def _meta(suffix: str) -> str:
    return f'm[f"{{p}}.{suffix}"]'


def _ser(expr, meta_of: dict) -> str | None:
    """An expression IR -> a Python string over ``m`` / ``p``, or None if it is not serializable."""
    kind = expr[0]
    if kind == "var":
        return _meta(meta_of[expr[1]]) if expr[1] in meta_of else None
    if kind == "const":
        return repr(expr[1])
    if kind == "bin":
        left, right = _ser(expr[2], meta_of), _ser(expr[3], meta_of)
        return f"({left} {_OP[expr[1]]} {right})" if left and right else None
    return None


def _known(x, meta_of: dict) -> bool:
    """The other operand of an inversion: a constant, or a var with a known metadata key."""
    return x[0] == "const" or (x[0] == "var" and x[1] in meta_of)


def _invert_elt(elt):
    """Invert a list-comp element that shifts the loop var by a constant: ``x+k`` <-> ``x-k``."""
    if elt[0] == "bin" and elt[2] == ("loopvar",) and elt[3][0] == "const":
        inv = {"Add": "Sub", "Sub": "Add"}.get(elt[1])
        if inv:
            return ("bin", inv, ("loopvar",), elt[3])
    return None


def _ser_loop(elt) -> str | None:
    """Serialize an inverted list-comp element with the loop var as ``x``."""
    return f"x {_OP[elt[1]]} {elt[3][1]!r}" if elt[0] == "bin" else None


def _invert_listcomp(expr, target: str, out_suffix: str) -> str | None:
    """``M = [x - k for x in A]`` with ``A`` the target -> ``A = [x + k for x in M]`` (a shift the
    inverse of the converter's). Only the iterated hparam inverts; the element must be a constant
    shift of the loop var."""
    elt, iter_var = expr[1], expr[2]
    if iter_var != target:
        return None
    inv = _invert_elt(elt)
    return f"[{_ser_loop(inv)} for x in {_meta(out_suffix)}]" if inv else None


def _invert(expr, target: str, meta_of: dict, out_suffix: str) -> str | None:
    """Solve ``M = expr`` for the hparam ``target`` (M is written to metadata ``out_suffix``).
    Only a single binary op with the target as one operand and the other operand known inverts;
    the inverse of ``*`` is ``//``, of ``+``/``-`` the opposite, and a target on the right of a
    ``-``/``/`` flips the order. A list comp inverts as a constant shift (see :func:`_invert_listcomp`)."""
    if expr[0] == "listcomp":
        return _invert_listcomp(expr, target, out_suffix)
    if expr[0] != "bin":
        return None
    _, op, left, right = expr
    M = _meta(out_suffix)
    if op == "Mult" and _known(right, meta_of) and left == ("var", target):
        return f"({M} // {_ser(right, meta_of)})"
    if op == "Mult" and _known(left, meta_of) and right == ("var", target):
        return f"({M} // {_ser(left, meta_of)})"
    if op == "Add" and _known(right, meta_of) and left == ("var", target):
        return f"({M} - {_ser(right, meta_of)})"
    if op == "Add" and _known(left, meta_of) and right == ("var", target):
        return f"({M} - {_ser(left, meta_of)})"
    if op == "Sub" and _known(right, meta_of) and left == ("var", target):
        return f"({M} + {_ser(right, meta_of)})"
    if op == "Sub" and _known(left, meta_of) and right == ("var", target):
        return f"({_ser(left, meta_of)} - {M})"
    return None


def _vars(expr) -> list:
    if expr[0] == "var":
        return [expr[1]]
    if expr[0] == "bin":
        return _vars(expr[2]) + _vars(expr[3])
    if expr[0] == "listcomp":
        return [expr[2]]  # the iterated hparam is the candidate
    return []


def derive(events: list, config: dict | None = None) -> dict:
    """``{config_key: expression_string}`` for the DERIVED keys invertible from the writes that
    fired. A key already a ``KEYS`` entry (a direct lookup) is left to the generic path."""
    add_x = ast_pass.index_add_x()
    writer_keys = ast_pass.index_writer_keys()
    fired = {e["location"]: e["method"] for e in events
             if e["kind"] == "writer" and e["method"] not in _PRIMITIVES}
    # the hparam -> metadata map, from the direct-var writes that fired (the KEYS entries)
    meta_of: dict = {}
    writes = []
    for loc, method in fired.items():
        hit = ast_pass.lookup(add_x, loc)
        if not hit:
            continue
        expr, suffix = hit.get("expr"), writer_keys.get(method)
        writes.append((expr, suffix))
        if expr and expr[0] == "var" and suffix:
            meta_of.setdefault(expr[1], suffix)
    out: dict = {}
    for expr, suffix in writes:
        if not expr or expr[0] not in ("bin", "listcomp") or not suffix:
            continue
        for target in _vars(expr):
            if target in meta_of:
                continue  # a direct lookup; the generic path already derives it
            inv = _invert(expr, target, meta_of, suffix)
            if inv:
                out[target] = inv
    if config is not None:
        section = config.get("text_config", config)
        layer_types = section.get("layer_types")
        if ("add_recurrent_layers" in fired.values() and isinstance(layer_types, list)
                and all(isinstance(x, str) for x in layer_types)
                and set(layer_types) <= {"linear_attention", "full_attention"}):
            # The converter appends full-attention entries for MTP layers. Flow wants the decoder
            # labels only, so drop those entries using nextn_predict_layers.
            out["layer_types"] = (
                '["linear_attention" if r else "full_attention" for r in '
                'm[f"{p}.attention.recurrent_layers"][:m[f"{p}.block_count"] - '
                'm.get(f"{p}.nextn_predict_layers", 0)]]'
            )
        rope = section.get("rope_parameters")
        suffixes = {writer_keys.get(method) for method in fired.values()}
        rope_keys = {"rope.freq_base", "rope.dimension_sections", "rope.dimension_count",
                     "attention.key_length"}
        if (isinstance(rope, dict) and rope.get("rope_type", "default") == "default"
                and rope.get("mrope_interleaved") is True and rope_keys <= suffixes):
            out["rope_parameters"] = (
                '{"rope_type": "default", "rope_theta": m[f"{p}.rope.freq_base"], '
                '"mrope_section": [s for s in m[f"{p}.rope.dimension_sections"] if s], '
                '"partial_rotary_factor": m[f"{p}.rope.dimension_count"] / '
                'm[f"{p}.attention.key_length"]}'
            )
    return out


def engine_defaults(config: dict) -> dict:
    """Return the llama.cpp-compatible defaults for config fields GGUF does not state.

    Explicit HF/metadata values are applied later by ``config.build`` and win over these defaults.
    The qwen4 converter gets 512 PLE parts from its HF config default when the checkpoint omits the
    field; its C++ graph uses sigmoid for the output gate. The converter/C++ RoPE fallback is
    default type, theta 10000, partial factor 0.25, and the usual interleaved sections.
    """
    section = config.get("text_config", config)
    model_type = config.get("model_type") or section.get("model_type", "")
    if model_type in {"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"}:
        return {
            "output_gate_type": "sigmoid",
            "split_ngram_parts": 512,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
            },
        }
    # Other architectures can add their own llama.cpp-compatible branches here.
    return {}


def tree_derived(events: list, config: dict, tree_paths: dict) -> dict:
    """Derive composed config rules only when the target tree supports them.

    The all-MoE tree has no dense FFN landings, so its shared-expert width is the only FFN width
    the file states. PLE rules are emitted only for a tree that actually contains PLE modules and
    for the metadata writes needed by each composition. The structured rules validate their inputs
    at flow load time; in particular, a prime sequence is accepted only for one PLE layer.
    """
    if not tree_paths:
        return {}
    section = config.get("text_config", config)
    writer_keys = ast_pass.index_writer_keys()
    suffixes = {writer_keys.get(e.get("method")) for e in events
                if e.get("kind") == "writer"}
    paths = list(tree_paths)
    out = {}

    shared = any(path.endswith(".mlp.shared_expert.gate_proj.weight") for path in paths)
    dense = any(path.endswith(".mlp.gate_proj.weight") for path in paths)
    if shared and not dense and "expert_shared_feed_forward_length" in suffixes:
        out["intermediate_size"] = {
            "kind": "metadata", "suffix": "expert_shared_feed_forward_length"}

    ple = any(".ple.ple_embedding." in path for path in paths)
    ple_writes = {"ple.layers", "ple.ngram_size", "ple.heads_per_ngram",
                  "ple.head_vocab_sizes", "ple.head_offsets",
                  "embedding_length_per_layer_input"}
    if ple and ple_writes <= suffixes:
        out["ple_embed_dim"] = {"kind": "ple_embed_dim", "optional": True}
        # Multiple PLE layers need a layer-aware prime sequence; do not pretend that the
        # single-layer canonicalization is valid for them.
        if len(section.get("ple_layer_ids") or []) == 1:
            out["ngram_vocab_size_base"] = {"kind": "prime_base", "optional": True}

    if "attention.compress_ratios" in suffixes:
        out["indexer_compress_ratio"] = {
            "kind": "first_nonzero", "suffix": "attention.compress_ratios"}
    return out


def mtp_split(events: list, drafter_paths: dict) -> dict:
    """Derive fused MTP input projections from pop order, cat geometry, and drafter shapes."""
    if not drafter_paths:
        return {}
    filters = [e for e in events if e["kind"] == "filter" and e.get("kept")]
    groups = {}
    for event in events:
        if event["kind"] == "mtp_fc_pop":
            bid = (event.get("producer") or {}).get("bid")
            groups.setdefault(bid, []).append(event)
    out = {}
    for bid, pops in groups.items():
        if bid is None or len(pops) != 2:
            continue
        targets = []
        for pop in pops:
            key = pop["key"]
            matches = [e for e in filters
                       if (e.get("mapped") or "").startswith(f"model.layers.{bid}.")
                       and e["mapped"].endswith(f".{key}.weight")
                       and e["name"].startswith("mtp.")]
            if len(matches) != 1:
                break
            targets.append(matches[0]["name"][len("mtp."):])
        else:
            tensors = [e for e in events if e["kind"] == "tensor"
                       and (e.get("producer") or {}).get("bid") == bid
                       and ".nextn.eh_proj." in e["name"]]
            for tensor in tensors:
                base = tensor["name"].split(".", 2)[2] if tensor["name"].startswith("blk.") \
                    else tensor["name"]
                producer = (tensor.get("producer") or {}).get("name")
                cats = [e for e in events if e["kind"] == "op"
                        and e["op"] == "aten.cat.default"
                        and (e.get("producer") or {}).get("name") == producer
                        and (e.get("out") or {}).get("shape") == tensor.get("shape")]
                for cat in cats:
                    axes = [x for x in cat["inputs"] if type(x) is int]
                    shapes = [x["shape"] for x in cat["inputs"] if isinstance(x, dict)]
                    if len(axes) != 1 or len(shapes) != 2:
                        continue
                    axis = axes[0]
                    if axis not in (0, 1) or any(
                            drafter_paths.get(target) != shape
                            for target, shape in zip(targets, shapes)):
                        continue
                    if sum(shape[axis] for shape in shapes) != tensor["shape"][axis]:
                        continue
                    out[base] = {"targets": targets, "axis": axis}
                    break
                if base in out:
                    break
    return out


def backed(events: list, tree_paths: dict, prefix: str) -> list:
    """Tree paths for tensors read as config-backed constants, validated against the skeleton."""
    originals = {}
    for event in events:
        if event["kind"] == "filter" and event.get("kept") and event.get("mapped") != event["name"]:
            originals.setdefault(event["mapped"], event["name"])
    out = set()
    for event in events:
        if event["kind"] != "backed":
            continue
        name = event["name"]
        original = originals.get(name, name)
        candidates = []
        if name.startswith("model."):
            candidates.append(prefix + name)
        if original.startswith("model.language_model."):
            candidates.append(prefix + "model." + original[len("model.language_model."):])
        candidates.append(name)
        out.update(path for path in candidates if path in tree_paths)
    return sorted(out)


def shard_tables(events: list, tree_paths: dict, config: dict, prefix: str) -> dict:
    """Derive flat-table-to-shard rules from tree shard paths and shapes."""
    section = config.get("text_config", config)
    parts = section.get("split_ngram_parts")
    if not isinstance(parts, int) or isinstance(parts, bool) or parts <= 0:
        return {}
    layer_write = next((e for e in events if e["kind"] == "writer"
                        and e["method"] == "add_ple_layers"), None)
    if layer_write is None or not layer_write.get("args"):
        return {}
    layer_values = layer_write["args"][0]
    if not isinstance(layer_values, list):
        return {}
    groups = {}
    for path, shape in tree_paths.items():
        normalized = path[len(prefix):] if prefix and path.startswith(prefix) else path
        match = re.match(r"model\.layers\.(\d+)\.(.*)\.shards\.(\d+)\.weight$", normalized)
        if not match:
            continue
        layer, tail, index = match.groups()
        groups.setdefault((int(layer), tail), []).append((int(index), shape))
    tensors = [e for e in events if e["kind"] == "tensor" and not e["name"].startswith("blk.")]
    out = {}
    for (layer, tail), shards in groups.items():
        shards.sort()
        if [index for index, _ in shards] != list(range(len(shards))) or len(shards) != parts:
            continue
        if int(layer) not in layer_values:
            continue
        shapes = [shape for _, shape in shards]
        matches = []
        for tensor in tensors:
            shape = tensor.get("shape")
            if not shape:
                continue
            axes = []
            for axis in (0, 1):
                if len(shape) != len(shapes[0]):
                    continue
                if all(len(s) == len(shape) and
                       all(s[d] == shape[d] for d in range(len(shape)) if d != axis)
                       for s in shapes) and sum(s[axis] for s in shapes) == shape[axis]:
                    axes.append(axis)
            if len(axes) == 1:
                matches.append((tensor, axes[0]))
        if len(matches) != 1:
            continue
        tensor, axis = matches[0]
        out[tensor["name"]] = {
            "target": f"model.layers.{{layer}}.{tail}.shards.{{shard}}.weight",
            "layer": "ple.layers", "layer_index": layer_values.index(layer),
            "parts": "split_ngram_parts", "axis": axis,
        }
    return out


def checkpoint_close(tokenizer) -> str | None:
    """Return EOS when a rendered turn ends with it; otherwise leave the marker curated."""
    eos = getattr(tokenizer, "eos_token", None)
    if not eos:
        return None
    try:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=False)
    except Exception:
        return None
    return eos if isinstance(text, str) and text.rstrip().endswith(eos) else None


def config_overrides(events: list) -> dict:
    """Declarative config corrections visible in the converter's metadata writes."""
    if any(e["kind"] == "writer" and e["method"] == "add_ple_eos_token_id" for e in events):
        return {"eos_token_id": "ple.eos_token_id"}
    return {}


def derive_prefix(nodes: list) -> str | None:
    """The wrapper prefix the converter's ``filter_tensors`` strips from every HF name (flow adds it
    back as ``PREFIX``). Read off the repair nodes: the GGUF name is the HF name with one wrapper
    segment removed (a dot-delimited segment, so a shared prefix like ``language``/``layers`` does not
    confuse it). Nodes that are not a single-segment removal are a different kind of repair (the MTP
    filter chain) and are skipped; the rest must agree on one segment, else it stays curated (None)."""
    segs = set()
    for n in nodes:
        if n["kind"] != "repair":
            continue
        hf, gguf = n["context"]["hf"].split("."), n["context"]["gguf"].split(".")
        for i in range(len(hf)):
            if hf[:i] + hf[i + 1:] == gguf:
                segs.add(hf[i] + ".")
                break
    return segs.pop() if len(segs) == 1 else None