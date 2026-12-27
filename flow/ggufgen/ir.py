"""Stage ④: normalize the raw trace into IR nodes (§6 of the design).

Minimal for Phase 1 -- one node per behavior the compiler will eventually need a vocabulary entry
for. Harness artifacts (the arange generator's arange/empty/to/reshape-to-device and the conj/neg
resolvers) are not converter behavior and are dropped; everything else becomes an IR node:

``writer``  -> ``meta``        (a metadata key write; the primitive add_key_value/add_string/... it
                             delegates to are internal and skipped, and the §5.5 AST pass attaches
                             the HF config keys it was built from)
``filter``  -> ``rename`` / ``skip``   (an HF name mapped to a GGUF name, or dropped)
``op``      -> ``fuse`` / ``split`` / ``op``   (cat/stack, slice, everything else)
``buffer``  -> ``buffer``   (a merge half modify_tensors buffered; the SPLIT entry's input)

``tensor`` events are the compiler's *output*, not input, and carry no rule; ``hparam`` reads are
inputs to derivations, not rules. ``Skip`` is recorded, never compiled (design §6).
"""

try:  # package context (tests, later phases); the worker imports these as top-level modules
    from . import ast_pass
except ImportError:
    import ast_pass

# the writer primitives every add_X delegates to -- internal, not semantic writes
_WRITER_PRIMITIVES = frozenset({
    "add_key_value", "add_string", "add_array", "add_bool", "add_tensor_info",
    "add_uint8", "add_uint16", "add_uint32", "add_uint64",
    "add_int8", "add_int16", "add_int32", "add_int64", "add_float32", "add_float64",
})

_ADD_X_INDEXES: dict = {}


def _add_x_index(hparam_keys=None) -> dict:
    """The §5.5 add_X index (it parses the whole conversion/ tree), cached per config-key set: a
    ``find_hparam`` resolves to the candidate the config has, so the index depends on the keys."""
    key = frozenset(hparam_keys) if hparam_keys is not None else None
    if key not in _ADD_X_INDEXES:
        _ADD_X_INDEXES[key] = ast_pass.index_add_x(hparam_keys)
    return _ADD_X_INDEXES[key]

# op kinds that are never a converter rule: the arange generator's materialization and the
# generic dtype/contiguity plumbing prepare_tensors adds around every tensor
_PLUMBING_OPS = frozenset({
    "aten.arange.default", "aten.empty.memory_format", "aten.to.dtype",
    "aten.to.dtype_layout", "aten.detach.default",
    "aten.resolve_conj.default", "aten.resolve_neg.default",
})
_FUSE_OPS = frozenset({"aten.cat.default", "aten.stack.default"})
_SPLIT_OPS = frozenset({"aten.slice.Tensor"})


def to_ir(events: list, hparam_keys=None) -> list:
    """The IR nodes for a trace, in trace order. ``hparam_keys`` (the config's keys) lets a
    ``find_hparam`` resolve to the key the config actually has."""
    # producer source -> the one GGUF output it produced, so an op can name its landing. A source
    # feeding several outputs (a fused projection split in two) is ambiguous and gets no output.
    counts, sole = {}, {}
    for e in events:
        if e["kind"] == "tensor":
            src = (e.get("producer") or {}).get("name")
            if src is not None:
                counts[src] = counts.get(src, 0) + 1
                sole[src] = e["name"]
    outputs = {src: name for src, name in sole.items() if counts[src] == 1}

    nodes = []
    for e in events:
        kind = e["kind"]
        if kind == "writer":
            if e["method"] in _WRITER_PRIMITIVES:
                continue  # internal delegation; the high-level add_X is the semantic write
            hparams = (ast_pass.lookup(_add_x_index(hparam_keys), e["location"]) or {}).get("hparams", [])
            nodes.append({"kind": "meta", "location": e["location"],
                          "context": {"method": e["method"], "args": e["args"],
                                      "kwargs": e["kwargs"], "hparams": hparams}})
        elif kind == "filter":
            if not e["kept"]:
                nodes.append({"kind": "skip", "location": e["location"],
                              "context": {"name": e["name"]}})
            elif e["mapped"] != e["name"]:
                # a filter_tensors wrapper/suffix repair (e.g. stripping "language_model.") --
                # flow-side PREFIX, recorded but not a NAME_MAP rule
                nodes.append({"kind": "repair", "location": e["location"],
                              "context": {"hf": e["name"], "gguf": e["mapped"]}})
        elif kind == "tensor":
            src = (e.get("producer") or {}).get("name")
            if src is not None and src != e["name"]:
                # the HF -> GGUF rename; flow's NAME_MAP is its inverse (the tree is HF-named, §6.1)
                nodes.append({"kind": "rename", "location": e["location"],
                              "context": {"hf": src, "gguf": e["name"]}})
        elif kind == "buffer":
            # a merge half that modify_tensors buffered (no yield); the SPLIT entry reads these
            nodes.append({"kind": "buffer", "location": e["location"],
                          "context": {"name": e["name"], "bid": e["bid"],
                                      "merged": e["merged"], "idx": e["idx"]}})
        elif kind == "op":
            node = _op_node(e, outputs)
            if node is not None:
                nodes.append(node)
    return nodes


def _op_node(e: dict, outputs: dict) -> dict | None:
    op = e["op"]
    if op in _PLUMBING_OPS:
        return None
    # the arange generator marks itself; its reshape/to are materialization, not a rule
    producer = e.get("producer") or {}
    if producer.get("producer") == "gen":
        return None
    context = {"op": op, "out": e.get("out"), "inputs": e["inputs"], "producer": producer,
               "output": outputs.get(producer.get("name"))}
    if op in _FUSE_OPS:
        kind = "fuse"
    elif op in _SPLIT_OPS:
        kind = "split"
        # slice operands after the tensor: start, end, step (dim omitted -> whole axis)
        scalars = [a for a in e["inputs"] if not isinstance(a, dict)]
        context["slice"] = scalars
    else:
        kind = "op"
    return {"kind": kind, "location": e["location"], "context": context}