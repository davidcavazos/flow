"""Phase 3: the ground-truth diff (§11.1) -- generated rules vs the hand-written ``models/<arch>.py``.

Runs in the CLI parent: it imports flow to load the hand-written module, which the worker (kept
free of flow) cannot. For each rule category both sides carry, report exact matches, mismatches,
and what each side has that the other does not -- the gap the generator still has to close
(FUSED/SPLIT/REORDER, curated keys, inherited entries).
"""

import importlib

CATEGORIES = ("NAME_MAP", "ROOT_MAP", "OPS", "KEYS")


def _norm(value):
    """JSON turns tuples into lists; compare sequences by content, not type."""
    return tuple(value) if isinstance(value, (list, tuple)) else value


def diff(arch: str, rules: dict) -> dict:
    module = importlib.import_module(f"flow.formats.gguf.models.{arch}")
    out = {}
    for attr in CATEGORIES:
        truth = getattr(module, attr, None) or {}
        gen = rules.get(attr, {})
        match = sum(1 for k in gen if k in truth and _norm(truth[k]) == _norm(gen[k]))
        mismatch = {k: (gen[k], truth[k]) for k in gen if k in truth and _norm(truth[k]) != _norm(gen[k])}
        missing = {k: truth[k] for k in truth if k not in gen}
        extra = {k: gen[k] for k in gen if k not in truth}
        out[attr] = {"match": match, "mismatch": mismatch, "missing": missing, "extra": extra,
                     "truth_total": len(truth), "gen_total": len(gen)}
    return out


def format_report(arch: str, result: dict) -> str:
    lines = [f"ground-truth diff: {arch}"]
    for attr, r in result.items():
        lines.append(f"  {attr}: {r['match']}/{r['truth_total']} reproduced "
                     f"({r['gen_total']} generated, {len(r['missing'])} missing, "
                     f"{len(r['extra'])} extra)")
        for k, (g, t) in r["mismatch"].items():
            lines.append(f"    mismatch {k}: generated {g!r} != hand-written {t!r}")
    return "\n".join(lines)