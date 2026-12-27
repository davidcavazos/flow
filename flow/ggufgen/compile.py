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


def compile_ir(nodes: list, collect_errors: bool = False,
               merges: list | None = None, tensor_names: dict | None = None) -> tuple:
    """Compile IR nodes to flow rule fragments. Returns ``(compiled, failed)``.

    ``compiled`` is a list of rule fragments (``{"OPS": {...}}``, ``{"SPLIT": {...}}``, ...); a later
    phase merges them into the arch JSON. ``failed`` holds one error per node no vocabulary entry
    covers, or stops at the first when ``collect_errors`` is false.

    ``merges`` (``[(merged, [part_a, part_b], linear_only)]``, enum names) and ``tensor_names``
    (enum -> name template, gguf-py's ``TENSOR_NAMES``) feed the SPLIT entry: they say which fuse
    is a shared-input merge and what the two landings are called.
    """
    halves = _merge_halves(nodes)
    neg_exp = _neg_exp_sites(nodes)
    fused, fuse_sources = _fuse_map(nodes)
    compiled, failed = [], []
    for node in nodes:
        kind = node["kind"]
        if kind in ("skip", "repair", "buffer"):
            continue  # recorded, not a rule (drops, PREFIX repairs, merge mechanics)
        if kind == "rename" and _match_merge(node["context"].get("gguf"), merges, tensor_names):
            continue  # the merged tensor: SPLIT's landing rows supersede its rename
        if kind == "split" and (node["context"].get("producer") or {}).get("name") in fuse_sources:
            continue  # the slice that performs a fuse; FUSED carries the rule
        try:
            compiled.append(_emit(node, halves, merges, tensor_names, neg_exp))
        except errors.GenError as e:
            e.context["node"] = node
            if not collect_errors:
                raise
            failed.append(e)
    if fused:
        compiled.append(fused)
    return compiled, failed


def _fuse_map(nodes: list) -> tuple:
    """(FUSED fragment or None, the fused HF sources). Group the renames by HF source: a source
    feeding several GGUF outputs is what the converter split, which flow's FUSED stacks back into
    one module (the inverse). The rename-derived NAME_MAP rows stay valid; only the slice nodes are
    fuse mechanics. A source flow does not fuse (qwen4exp's experts) is still emitted -- a candidate
    the ground-truth diff settles."""
    by_hf: dict = {}
    for node in nodes:
        if node["kind"] == "rename":
            by_hf.setdefault(node["context"]["hf"], []).append(node["context"]["gguf"])
    fused, sources = {}, set()
    for hf, ggufs in by_hf.items():
        outs = list(dict.fromkeys(ggufs))  # unique, in trace order (the stack order)
        if len(outs) > 1:
            sources.add(hf)
            fused[hf_suffix(hf)] = [suffix(g) for g in outs]
    return ({"FUSED": fused} if fused else None), sources


def _emit(node: dict, halves: dict, merges: list | None, tensor_names: dict | None, neg_exp: set):
    """One IR node -> a flow rule fragment. Entries are added as the vocabulary grows."""
    if node["kind"] == "op":
        rule = _emit_op(node, neg_exp)
        if rule is not None:
            return rule
    if node["kind"] == "meta":
        rule = _emit_meta(node)
        if rule is not None:
            return rule
    if node["kind"] == "fuse":
        rule = _emit_fuse(node, halves, merges, tensor_names)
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


_EXP_NEG = ("aten.exp.default", "aten.neg.default")


def _neg_exp_sites(nodes: list) -> set:
    """The (producer, location) sites where the converter ran ``-exp(x)`` (an exp and a neg at one
    site) -- the closed-form value-op the log_negate entry inverts."""
    seen: dict = {}
    for node in nodes:
        if node["kind"] != "op":
            continue
        ctx = node["context"]
        if ctx["op"] in _EXP_NEG:
            key = ((ctx.get("producer") or {}).get("name"), node["location"])
            seen.setdefault(key, set()).add(ctx["op"])
    return {k for k, v in seen.items() if v == set(_EXP_NEG)}


def _emit_op(node: dict, neg_exp: set):
    """Op nodes. The closed-form value-ops: ``1 + w`` -> minus_one, ``-exp(x)`` -> log_negate,
    a 2D squeeze (a conv kernel) -> reshape_last."""
    ctx = node["context"]
    if ctx["op"] == "aten.add.Tensor" and _adds_one(ctx) and ctx.get("output"):
        return {"OPS": {suffix(ctx["output"]): ("minus_one",)}}
    if ctx["op"] in _EXP_NEG and ctx.get("output"):
        # both ops of the -exp chain emit; the OPS dict dedupes to one row
        site = ((ctx.get("producer") or {}).get("name"), node["location"])
        if site in neg_exp:
            return {"OPS": {suffix(ctx["output"]): ("log_negate",)}}
    if ctx["op"] in ("aten.squeeze.default", "aten.squeeze.dim") and ctx.get("output"):
        if len((ctx.get("out") or {}).get("shape") or []) == 2:
            return {"OPS": {suffix(ctx["output"]): ("reshape_last",)}}
    return None


def _merge_halves(nodes: list) -> dict:
    """(bid, merged) -> {idx: HF name}, from the buffered-tensor events."""
    halves: dict = {}
    for node in nodes:
        if node["kind"] == "buffer":
            c = node["context"]
            halves.setdefault((c["bid"], c["merged"]), {})[c["idx"]] = c["name"]
    return halves


def _merge_name(gguf: str, merges: list | None, tensor_names: dict | None) -> tuple | None:
    """The merge whose formatted name is ``gguf``, or None. A reorder cat (in_proj_qkv's q/k/v
    rejoin, the conv1d rejoin) matches no merge and stays an error for the REORDER entry."""
    if gguf is None or not merges or not tensor_names:
        return None
    bid = int(gguf.split(".")[1]) if gguf.startswith("blk.") else None
    for merged, parts, _ in merges:
        template = (tensor_names or {}).get(merged)
        if template is None:
            continue
        if "{bid}" in template:
            if bid is not None and template.format(bid=bid) + ".weight" == gguf:
                return merged, parts
        elif template + ".weight" == gguf:
            return merged, parts
    return None


def _match_merge(gguf: str, merges: list | None, tensor_names: dict | None) -> bool:
    return _merge_name(gguf, merges, tensor_names) is not None


def _emit_fuse(node: dict, halves: dict, merges: list | None, tensor_names: dict | None):
    """fuse -> SPLIT + the landings' NAME_MAP rows: a shared-input merge writes one GGUF tensor
    from two HF halves (``[a | b]`` along the rows); flow runs the inverse -- split the file tensor
    and land each slice under its own name, taking that name's ops. The order is the merge's own
    (``_SHARED_INPUT_MERGES`` parts order); the HF sources come from the buffered halves."""
    out = node["context"].get("output")
    match = _merge_name(out, merges, tensor_names)
    if match is None:
        return None
    merged, parts = match
    bid = int(out.split(".")[1])
    landings = [tensor_names[p].format(bid=bid) + ".weight" for p in parts]
    got = halves.get((bid, merged))
    if got is None or len(got) != len(parts):
        raise errors.GenError(node["location"], {"output": out, "merged": merged},
                              "a merge half went unrecorded; check install_merge_tracking")
    return {"SPLIT": {suffix(out): [suffix(l) for l in landings]},
            "NAME_MAP": {suffix(l): hf_suffix(got[i]) for i, l in enumerate(landings)}}


def _adds_one(ctx: dict) -> bool:
    """``tensor + 1``: a scalar operand equal to 1 (the converter's zero-centred norm offset)."""
    return any(a == 1 and not isinstance(a, dict) for a in ctx["inputs"])