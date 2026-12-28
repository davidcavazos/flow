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


# The tree does not always spell a routed expert the way HF does. mlx-vlm stacks them under
# ``switch_mlp.{proj}_proj.weight`` (its ``SwitchGLU``), not HF's fused ``experts.gate_up_proj``,
# and the store's expert regexes (PEREXPERT_RE/STACKED_RE) key on that spelling -- an ``experts.*``
# target groups as ``fused`` (no projection) and is flagged unstreamable. The converter's expert
# split (conversion/qwen.py) already produces the separate projections; the tree's name is a
# flow-side fact the trace cannot state, so the rule completes it here. Verified: the hand-written
# qwen35/qwen4exp tables map ``ffn_*_exps`` to ``switch_mlp.*_proj.weight``, and ``flow inspect`` on
# the swift canary is "supported yes" only with that spelling.
_EXPERT_PROJECTIONS = ("gate", "up", "down")


def _is_routed_expert(suffix: str) -> bool:
    """A routed expert's tree suffix (``.mlp.experts.*``), as opposed to a shared expert's
    (``.mlp.shared_expert.*``) -- the former the tree stacks under ``switch_mlp``."""
    return suffix.startswith(".mlp.experts.")


def _expert_target(gguf_suffix: str) -> str | None:
    """The tree target for a routed expert tensor: ``.ffn_gate_exps.weight`` ->
    ``.mlp.switch_mlp.gate_proj.weight``. The projection is the one the converter's split names
    (gate/up/down); anything else is left to the caller (None)."""
    if gguf_suffix.startswith(".ffn_") and gguf_suffix.endswith("_exps.weight"):
        proj = gguf_suffix[len(".ffn_"):-len("_exps.weight")]
        if proj in _EXPERT_PROJECTIONS:
            return f".mlp.switch_mlp.{proj}_proj.weight"
    return None


def compile_ir(nodes: list, collect_errors: bool = False,
               merges: list | None = None, tensor_names: dict | None = None,
               config: dict | None = None) -> tuple:
    """Compile IR nodes to flow rule fragments. Returns ``(compiled, failed)``.

    ``compiled`` is a list of rule fragments (``{"OPS": {...}}``, ``{"SPLIT": {...}}``, ...); a later
    phase merges them into the arch JSON. ``failed`` holds one error per node no vocabulary entry
    covers, or stops at the first when ``collect_errors`` is false.

    ``merges`` (``[(merged, [part_a, part_b], linear_only)]``, enum names) and ``tensor_names``
    (enum -> name template, gguf-py's ``TENSOR_NAMES``) feed the SPLIT entry: they say which fuse
    is a shared-input merge and what the two landings are called. ``config`` (the model's hparams)
    feeds the REORDER entry's symbolic head-dim / front forms.
    """
    halves = _merge_halves(nodes)
    neg_exp = _neg_exp_sites(nodes)
    fused, fuse_sources = _fuse_map(nodes)
    reorder, reorder_producers = _reorder_map(nodes, merges, tensor_names, config)
    mtp_special, mtp_suppress = _mtp_special_map(nodes)
    compiled, failed = [], []
    for node in nodes:
        kind = node["kind"]
        if kind in ("skip", "repair", "buffer"):
            continue  # recorded, not a rule (drops, PREFIX repairs, merge mechanics)
        if kind == "rename" and _match_merge(node["context"].get("gguf"), merges, tensor_names):
            continue  # the merged tensor: SPLIT's landing rows supersede its rename
        if kind == "rename" and node["context"]["gguf"] in mtp_suppress:
            continue  # a nextn tensor: MTP_SPECIAL/MTP_SPLIT carry it, not NAME_MAP
        producer = (node["context"].get("producer") or {}).get("name")
        if producer in fuse_sources and (kind == "split"
                                         or node["context"].get("op") == "aten.contiguous.default"):
            continue  # the slice/contiguous that performs a fuse; FUSED carries the rule
        if producer in reorder_producers and _is_reorder_op(node):
            continue  # the converter's v-head reorder; REORDER carries the rule
        if (kind == "fuse" and producer in reorder_producers
                and not _match_merge(node["context"].get("output"), merges, tensor_names)):
            continue  # the rejoin after a v-head reorder (a merge cat is SPLIT's, not this)
        try:
            compiled.append(_emit(node, halves, merges, tensor_names, neg_exp))
        except errors.GenError as e:
            e.context["node"] = node
            if not collect_errors:
                raise
            failed.append(e)
    if fused:
        compiled.append(fused)
    if reorder:
        compiled.append(reorder)
    if mtp_special:
        compiled.append(mtp_special)
    return compiled, failed


def _mtp_special_map(nodes: list) -> tuple:
    """(MTP_SPECIAL fragment or None, the nextn GGUF names whose NAME_MAP row is superseded).

    The MTP head's fusion tensors are the one place the tree is neither HF-named nor spelled by the
    main table: the drafter is filled by ``mtp.fill`` from ``MTP_SPECIAL`` (drafter paths), and the
    hand-written file keeps them out of NAME_MAP. The values are the canonical HF head names -- the
    hand-rolled head's ``state_dict`` keys minus ``mtp.`` -- and the trace carries the whole chain:
    the filter event (head -> the converter's intermediate name, a ``repair`` node) and the rename
    event (intermediate -> GGUF). Inverting both recovers the head name per nextn tensor; the op
    rides from the same ``+1`` detection the OPS vocabulary uses. The fused ``eh_proj`` (a cat whose
    operands the trace records without names) is left to ``MTP_SPLIT`` (flow-side)."""
    repairs = {n["context"]["gguf"]: n["context"]["hf"] for n in nodes if n["kind"] == "repair"}
    plus_one = {(n["context"].get("producer") or {}).get("name") for n in nodes
                if n["context"].get("op") == "aten.add.Tensor" and _adds_one(n["context"])}
    fuse_outs = {n["context"].get("output") for n in nodes if n["kind"] == "fuse"}
    special, suppress = {}, set()
    for node in nodes:
        if node["kind"] != "rename":
            continue
        gguf = node["context"]["gguf"]
        if ".nextn." not in gguf:
            continue
        suppress.add(gguf)
        if gguf in fuse_outs:
            continue                      # the fused eh_proj: MTP_SPLIT owns it
        head = repairs.get(node["context"]["hf"])
        if not head or not head.startswith("mtp.") or head.startswith("mtp.layers."):
            continue                      # the decoder-layer tensors ride the main NAME_MAP
        base = gguf.split(".", 2)[2]      # drop "blk.{n}.": the key mtp.fill looks up
        op = ("minus_one",) if node["context"]["hf"] in plus_one else None
        special[base] = (head[len("mtp."):], op)
    return ({"MTP_SPECIAL": special} if special else None), suppress


# the ops _reorder_v_heads runs (reshape to [k, r, hd], swap, reshape back) and the 1D-param
# wrapping around them; a plain squeeze is left alone (it may carry reshape_last)
_REORDER_OPS = frozenset({"aten.reshape.default", "aten.permute.default", "aten.contiguous.default",
                          "aten.unsqueeze.default", "aten.squeeze.dim"})


def _is_reorder_op(node: dict) -> bool:
    return node["kind"] == "split" or node["context"].get("op") in _REORDER_OPS


def _adjacent_swap(inputs: list) -> int | None:
    """axis if a permute operand swaps two adjacent dims, else None."""
    for v in inputs:
        if isinstance(v, list) and len(v) >= 2 and all(isinstance(x, int) for x in v):
            diff = [i for i, x in enumerate(v) if x != i]
            if len(diff) == 2 and diff[1] == diff[0] + 1:
                return diff[0]
    return None


def _reorder_map(nodes: list, merges: list | None, tensor_names: dict | None,
                 config: dict | None) -> tuple:
    """(REORDER fragment or None, the producers whose ops are reorder mechanics).

    The converter's ``_reorder_v_heads`` reshapes the axis into ``[k, r, hd]`` and swaps k and r;
    flow undoes it with a reorder keyed on the tensor's landing. ``axis`` comes from the permute,
    ``hd``/``k``/``r`` from the reshape, ``front`` from the tail slice (the reordered region's row
    offset); ``hd``/``front`` take the config's symbolic forms (``vhd``/``2kd``). A merge half lands
    under its part's name; a direct output under its rename."""
    if not config:
        return None, set()
    vhd, khd = config.get("linear_value_head_dim"), config.get("linear_key_head_dim")
    merge_parts = {m: parts for m, parts, _ in (merges or ())}
    landings: dict = {}
    for node in nodes:
        if node["kind"] == "buffer":
            c = node["context"]
            parts = merge_parts.get(c["merged"]) or ()
            tmpl = (tensor_names or {}).get(parts[c["idx"]]) if c["idx"] < len(parts) else None
            if tmpl:
                landings[c["name"]] = suffix(tmpl.format(bid=c["bid"]) + ".weight")
    for node in nodes:
        if node["kind"] == "rename":
            landings.setdefault(node["context"]["hf"], suffix(node["context"]["gguf"]))
    ops: dict = {}
    for node in nodes:
        if node["kind"] in ("op", "split"):
            p = (node["context"].get("producer") or {}).get("name")
            if p:
                ops.setdefault(p, []).append(node)
    reorder, consume = {}, set()
    for producer, ons in ops.items():
        perm = next((n for n in ons if n["context"].get("op") == "aten.permute.default"), None)
        reshapes = [n for n in ons if n["context"].get("op") == "aten.reshape.default"]
        if perm is None or not reshapes:
            continue
        axis = _adjacent_swap(perm["context"].get("inputs") or [])
        landing = landings.get(producer)
        if axis is None or landing is None:
            continue
        shape = reshapes[0]["context"].get("out", {}).get("shape") or []
        if len(shape) <= axis + 2:
            continue
        hd, k = shape[axis + 2], shape[axis]
        front = max((s[1] for n in ons if n["context"].get("op") == "aten.slice.Tensor"
                     for s in [n["context"].get("slice") or []] if len(s) >= 2), default=0)
        hd_spec = "vhd" if vhd is not None and hd == vhd else hd
        front_spec = "2kd" if khd is not None and front == 2 * khd * k else front
        reorder[landing] = (axis, hd_spec, front_spec)
        consume.add(producer)
    return ({"REORDER": reorder} if reorder else None), consume


def _fuse_map(nodes: list) -> tuple:
    """(FUSED fragment or None, the fused HF sources). Group the renames by HF source: a source
    feeding several GGUF outputs is what the converter split, which flow's FUSED stacks back into
    one module (the inverse). The rename-derived NAME_MAP rows stay valid; only the slice nodes are
    fuse mechanics. A routed expert is the one source flow does not fuse: its halves are separate
    ``switch_mlp`` projections (NAME_MAP carries them), so it stays a fuse *source* -- its slice and
    contiguous are still mechanics -- but leaves the FUSED table."""
    by_hf: dict = {}
    for node in nodes:
        if node["kind"] == "rename":
            by_hf.setdefault(node["context"]["hf"], []).append(node["context"]["gguf"])
    fused, sources = {}, set()
    for hf, ggufs in by_hf.items():
        outs = list(dict.fromkeys(ggufs))  # unique, in trace order (the stack order)
        if len(outs) > 1:
            sources.add(hf)
            if not _is_routed_expert(hf_suffix(hf)):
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
    wrapper differences are flow-side and merged from the custom module. A routed expert is the one
    layer tensor the tree does not spell HF's way: it lands under ``switch_mlp`` (see the note above
    ``_is_routed_expert``), so its target is completed from the GGUF projection, not the HF name."""
    ctx = node["context"]
    gguf, hf = ctx["gguf"], ctx["hf"]
    if gguf.startswith("blk."):
        target = hf_suffix(hf)
        if _is_routed_expert(target):
            target = _expert_target(suffix(gguf)) or target
        return {"NAME_MAP": {suffix(gguf): target}}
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