"""Stage ④: normalize the raw trace into IR nodes (§6 of the design).

Minimal for Phase 1 -- one node per behavior the compiler will eventually need a vocabulary entry
for. Harness artifacts (the arange generator's arange/empty/to/reshape-to-device and the conj/neg
resolvers) are not converter behavior and are dropped; everything else becomes an IR node:

``writer``  -> ``meta``        (a metadata key write)
``filter``  -> ``rename`` / ``skip``   (an HF name mapped to a GGUF name, or dropped)
``op``      -> ``fuse`` / ``split`` / ``op``   (cat/stack, slice, everything else)

``tensor`` events are the compiler's *output*, not input, and carry no rule; ``hparam`` reads are
inputs to derivations, not rules. ``Skip`` is recorded, never compiled (design §6).
"""

# op kinds that are never a converter rule: the arange generator's materialization and the
# generic dtype/contiguity plumbing prepare_tensors adds around every tensor
_PLUMBING_OPS = frozenset({
    "aten.arange.default", "aten.empty.memory_format", "aten.to.dtype",
    "aten.to.dtype_layout", "aten.detach.default",
    "aten.resolve_conj.default", "aten.resolve_neg.default",
})
_FUSE_OPS = frozenset({"aten.cat.default", "aten.stack.default"})
_SPLIT_OPS = frozenset({"aten.slice.Tensor"})


def to_ir(events: list) -> list:
    """The IR nodes for a trace, in trace order."""
    nodes = []
    for e in events:
        kind = e["kind"]
        if kind == "writer":
            nodes.append({"kind": "meta", "location": e["location"],
                          "context": {"method": e["method"], "args": e["args"],
                                      "kwargs": e["kwargs"]}})
        elif kind == "filter":
            if not e["kept"]:
                nodes.append({"kind": "skip", "location": e["location"],
                              "context": {"name": e["name"]}})
            elif e["mapped"] != e["name"]:
                nodes.append({"kind": "rename", "location": e["location"],
                              "context": {"hf": e["name"], "gguf": e["mapped"]}})
        elif kind == "op":
            node = _op_node(e)
            if node is not None:
                nodes.append(node)
    return nodes


def _op_node(e: dict) -> dict | None:
    op = e["op"]
    if op in _PLUMBING_OPS:
        return None
    # the arange generator marks itself; its reshape/to are materialization, not a rule
    if (e.get("producer") or {}).get("producer") == "gen":
        return None
    context = {"op": op, "out": e.get("out"), "inputs": e["inputs"],
               "producer": e.get("producer")}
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