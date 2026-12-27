"""Stage ⑤: the compiler. Phase 2 grows the vocabulary one entry at a time, error-driven (§13):
each entry maps an IR node to a flow rule fragment and has a unit test. A node no entry covers
raises a categorized error (design §7) -- the errors are the guide.

Fail-fast by default; ``collect_errors`` continues past the first failure and reports all of them
(the sweep's mode). ``Skip`` nodes are recorded, never compiled, and never error.
"""

try:  # package context (tests, later phases); the worker imports these as top-level modules
    from . import ast_pass, errors
except ImportError:
    import ast_pass, errors

_KEYS_INDEX = None


def _writer_keys() -> dict:
    """The §5.5 writer-method -> GGUF-key-suffix index, built once."""
    global _KEYS_INDEX
    if _KEYS_INDEX is None:
        _KEYS_INDEX = ast_pass.index_writer_keys()
    return _KEYS_INDEX


def suffix(name: str) -> str:
    """flow's rule key for a GGUF tensor name: the suffix after ``blk.N``, or the whole name for a
    root tensor -- the same split :func:`flow.formats.gguf.names.build` resolves on."""
    return "." + name.split(".", 2)[2] if name.startswith("blk.") else name


def hf_suffix(name: str) -> str:
    """The tree-path suffix of an HF name: what is left after ``model.layers.N.`` (the layer index
    is supplied by the map's consumer), or the whole name for a root tensor."""
    parts = name.split(".", 3)
    return "." + parts[3] if len(parts) == 4 and parts[0] == "model" and parts[1] == "layers" \
        and parts[2].isdigit() else name


def compile_ir(nodes: list, collect_errors: bool = False) -> tuple:
    """Compile IR nodes to flow rule fragments. Returns ``(compiled, failed)``.

    ``compiled`` is a list of rule fragments (``{"OPS": {...}}``, ``{"SPLIT": {...}}``, ...); a later
    phase merges them into the arch JSON. ``failed`` holds one error per node no vocabulary entry
    covers, or stops at the first when ``collect_errors`` is false.
    """
    compiled, failed = [], []
    for node in nodes:
        if node["kind"] in ("skip", "repair"):
            continue  # recorded, not a rule (drops and flow-side PREFIX/suffix repairs)
        try:
            compiled.append(_emit(node))
        except errors.GenError as e:
            e.context["node"] = node
            if not collect_errors:
                raise
            failed.append(e)
    return compiled, failed


def _emit(node: dict):
    """One IR node -> a flow rule fragment. Entries are added as the vocabulary grows."""
    if node["kind"] == "op":
        rule = _emit_op(node)
        if rule is not None:
            return rule
    if node["kind"] == "meta":
        rule = _emit_meta(node)
        if rule is not None:
            return rule
    if node["kind"] == "rename":
        return _emit_rename(node)
    raise errors.error_for_node(node)


def _emit_rename(node: dict):
    """rename -> NAME_MAP (a layer tensor's suffix -> its tree suffix) or ROOT_MAP (a root tensor).
    The tree is HF-named, so the inverted converter rename is the tree target (§6.1); the PREFIX and
    wrapper differences are flow-side and merged from the custom module."""
    ctx = node["context"]
    gguf, hf = ctx["gguf"], ctx["hf"]
    if gguf.startswith("blk."):
        return {"NAME_MAP": {suffix(gguf): hf_suffix(hf)}}
    return {"ROOT_MAP": {gguf: hf}}


def _emit_meta(node: dict):
    """meta -> KEYS: a writer method built from exactly one hparam key reads that key directly."""
    ctx = node["context"]
    hparams = ctx.get("hparams") or []
    suffix = _writer_keys().get(ctx["method"])
    if suffix and len(hparams) == 1:
        return {"KEYS": {hparams[0]: suffix}}
    return None


def _emit_op(node: dict):
    """Op nodes. First entry: a norm written as ``1 + w`` comes back down by one (OPS minus_one)."""
    ctx = node["context"]
    if ctx["op"] == "aten.add.Tensor" and _adds_one(ctx) and ctx.get("output"):
        return {"OPS": {suffix(ctx["output"]): ("minus_one",)}}
    return None


def _adds_one(ctx: dict) -> bool:
    """``tensor + 1``: a scalar operand equal to 1 (the converter's zero-centred norm offset)."""
    return any(a == 1 and not isinstance(a, dict) for a in ctx["inputs"])