"""Phase-0 worker: resolve -> synthetic checkpoint -> instrumented converter run -> trace JSON.

Run as a script file (``python flow/ggufgen/_worker.py ...``), not as ``-m flow.ggufgen._worker``:
importing the flow package pulls in the installed gguf, which would shadow the vendored gguf-py
the converter needs. The sibling modules import each other as top-level modules from this
directory and never import flow.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import compile as compiler  # noqa: E402  (the stub compiler; shadows nothing the worker uses)
import derive  # noqa: E402
import errors  # noqa: E402
import ir  # noqa: E402
import report  # noqa: E402
import resolve  # noqa: E402
import rows  # noqa: E402
import synth  # noqa: E402
import tree as tree_inspector  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", help="local directory, HF repo id, or HF URL")
    ap.add_argument("--arch", default=None)
    ap.add_argument("--outtype", choices=["f32", "f16", "bf16"], default="bf16")
    ap.add_argument("--shrink", type=int, default=8, help="width-shrink divisor")
    ap.add_argument("--trace", help="write the raw trace IR (JSON) here")
    ap.add_argument("--rules", help="write the compiled rules JSON here")
    ap.add_argument("--collect-errors", action="store_true",
                    help="report every unsupported node, not just the first")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    model_dir = resolve.resolve(args.model)
    print(f"resolved: {model_dir}", file=sys.stderr)

    synth_dir = resolve.CACHE / "_synth" / f"{model_dir.name}-s{args.shrink}"
    inventory = synth.build(model_dir, args.shrink, synth_dir)
    print(f"synthetic checkpoint: {synth_dir} ({len(inventory['tensors'])} tensors, "
          f"auto={inventory['auto']})", file=sys.stderr)

    import instrument
    rec = instrument.Recorder()
    meta = instrument.run(synth_dir, args.outtype, args.arch, rec)
    arch = meta["arch"]
    print(f"arch: {arch}", file=sys.stderr)

    counts = Counter(e["kind"] for e in rec.events)
    print("events: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())), file=sys.stderr)

    if args.trace:
        trace = {"model": args.model, "arch": arch, "synth_dir": str(synth_dir),
                 "shrink": args.shrink, "outtype": args.outtype, "events": rec.events}
        Path(args.trace).write_text(json.dumps(trace, indent=1, default=str))
        print(f"trace: {args.trace}", file=sys.stderr)

    # the compiler emits the rules it has vocabulary for; the rest error (the enumeration). The
    # config's keys let a find_hparam resolve to the candidate the config actually has.
    cfg = json.loads((synth_dir / "config.json").read_text())
    tree_paths, drafter_paths = {}, {}
    tree_defaults = {}
    tree_ok = False
    inspection_residuals = []

    def residual(rule, inspection, detail, key=None):
        if any(item.context.get("rule") == rule and item.context.get("key") == key
               for item in inspection_residuals):
            return
        context = {"rule": rule, "inspection": inspection, "detail": detail}
        if key:
            context["key"] = key
        inspection_residuals.append(errors.ResidualRequired(
            None, context, "retain a custom fallback or declare the missing rule"))

    try:
        inspected = tree_inspector.inspect(cfg, cfg.get("model_type", ""))
        tree_paths = inspected["paths"]
        tree_defaults = inspected["defaults"]
        tree_ok = True
    except Exception as e:
        rec.add("note", note=f"target tree inspection unavailable: {type(e).__name__}")
        residual("DEFAULTS", "target tree", type(e).__name__)
        if any(e["kind"] == "backed" for e in rec.events):
            residual("BACKED", "target tree", type(e).__name__)
        if any(e.get("method") == "add_ple_layers" for e in rec.events):
            residual("SHARD_TABLE", "target tree", type(e).__name__)
    try:
        drafter_paths = tree_inspector.drafter(cfg)
    except Exception as e:
        rec.add("note", note=f"drafter inspection unavailable: {type(e).__name__}")
        if any(e["kind"] == "mtp_fc_pop" for e in rec.events):
            residual("MTP_SPLIT", "drafter", type(e).__name__)
    hparam_keys = set(cfg) | set(cfg.get("text_config", cfg))
    nodes = ir.to_ir(rec.events, hparam_keys)
    compiled, failed = [], []
    try:
        compiled, failed = compiler.compile_ir(nodes,
                                               collect_errors=args.collect_errors,
                                               merges=meta["merges"],
                                               tensor_names=meta["tensor_names"],
                                               config={**cfg, **cfg.get("text_config", {})})
    except errors.GenError as e:
        failed = [e]
    rules: dict = {}
    for fragment in compiled:
        for key, value in fragment.items():
            rules.setdefault(key, {}).update(value)
    # §6.2: the computed metadata writes that invert cleanly become DERIVED expressions
    derived = derive.derive(rec.events, cfg)
    derived.update(derive.tree_derived(rec.events, cfg, tree_paths))
    defaults = derive.engine_defaults(cfg)
    defaults.update(tree_defaults)
    if defaults:
        rules.setdefault("DEFAULTS", {}).update(defaults)
    if derived:
        rules.setdefault("DERIVED", {}).update(derived)
    if not tree_ok:
        methods = {e.get("method") for e in rec.events if e.get("kind") == "writer"}
        if "add_expert_shared_feed_forward_length" in methods:
            residual("DERIVED", "target tree", "shared-expert FFN fallback", "intermediate_size")
        if "add_ple_head_vocab_sizes" in methods:
            residual("DERIVED", "target tree", "PLE composition", "ple_embed_dim")
            residual("DERIVED", "target tree", "PLE prime sequence", "ngram_vocab_size_base")
    elif any(".ple.ple_embedding." in path for path in tree_paths) \
            and len(cfg.get("text_config", cfg).get("ple_layer_ids") or []) != 1:
        residual("DERIVED", "PLE tree", "multiple PLE layers", "ngram_vocab_size_base")
    if tree_ok:
        paths = list(tree_paths)
        shared = any(path.endswith(".mlp.shared_expert.gate_proj.weight") for path in paths)
        dense = any(path.endswith(".mlp.gate_proj.weight") for path in paths)
        if shared and not dense and "intermediate_size" not in derived:
            residual("DERIVED", "tree metadata", "missing shared-expert width", "intermediate_size")
        if any(".ple.ple_embedding." in path for path in paths):
            for key in ("ple_embed_dim", "ngram_vocab_size_base"):
                if key not in derived:
                    residual("DERIVED", "PLE metadata", "incomplete PLE writes", key)
        if any(".self_attn.indexer." in path for path in paths) \
                and "indexer_compress_ratio" not in derived:
            residual("DERIVED", "indexer metadata", "missing compress ratios",
                     "indexer_compress_ratio")
    overrides = derive.config_overrides(rec.events)
    if overrides:
        rules["CONFIG_OVERRIDES"] = overrides
    # the mlx-vlm module is the config's own model_type; the wrapper prefix is what the converter's
    # filter_tensors strips (flow adds it back)
    if cfg.get("model_type"):
        rules["MODEL_TYPE"] = cfg["model_type"]
    prefix = derive.derive_prefix(nodes)
    if prefix:
        rules["PREFIX"] = prefix
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(synth_dir), trust_remote_code=True)
        close = derive.checkpoint_close(tokenizer)
    except Exception as e:
        close = None
        rec.add("note", note=f"tokenizer inspection unavailable: {type(e).__name__}")
        residual("CHECKPOINT_CLOSE", "tokenizer", type(e).__name__)
    if close:
        rules["CHECKPOINT_CLOSE"] = close
    backed = derive.backed(rec.events, tree_paths, prefix or "")
    if backed:
        rules["BACKED"] = backed
    mtp_split = derive.mtp_split(rec.events, drafter_paths)
    if mtp_split:
        rules["MTP_SPLIT"] = mtp_split
    shards = derive.shard_tables(rec.events, tree_paths, cfg, prefix or "")
    if shards:
        rules["SHARD_TABLE"] = shards
    # SPLIT landings need their source row counts. Fit them from weightless shape probes, but only
    # emit expressions for config keys flow can reconstruct from the generated rules.
    available = set(rules.get("KEYS", {})) | set(rules.get("DERIVED", {}))
    split_rows = rows.derive_split_rows(rec.events, cfg, inventory, meta["merges"],
                                        meta["tensor_names"], synth._inventory, available)
    if split_rows:
        rules["SPLIT_ROWS"] = split_rows
    failed.extend(inspection_residuals)
    if rules:
        print("rules: " + json.dumps(rules, sort_keys=True), file=sys.stderr)
    if args.rules:
        Path(args.rules).write_text(json.dumps(
            {"arch": arch, "rules": rules, "error_summary": report.summary_dict(failed),
             "residuals": [e.to_dict() for e in inspection_residuals]}, indent=1))
        print(f"rules: {args.rules}", file=sys.stderr)
    print(report.report(compiled, failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())