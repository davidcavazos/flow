"""Error reporting (§8 of the design): one descriptive block per error, then a summary grouped by
category with counts, plus the IR nodes that compiled cleanly (partial progress).
"""

from collections import Counter

try:  # package context (tests, later phases); the worker imports these as top-level modules
    from . import errors
except ImportError:
    import errors


def format_error(e: errors.GenError) -> str:
    lines = [f"[{e.category}] {e.location or '?'}"]
    for key, value in e.context.items():
        if key == "node":
            continue  # the IR node is for the summary, not the display
        lines.append(f"  {key}: {value!r}")
    lines.append(f"  action: {e.action}")
    return "\n".join(lines)


def report(compiled: list, failed: list) -> str:
    """The full report: every error, then the summary."""
    out = [format_error(e) for e in failed]
    out.append("")
    out.append(_summary(compiled, failed))
    return "\n".join(out)


def summary_dict(failed: list) -> dict:
    """The error breakdown as data (for the --emit-custom stub): category counts and the op kinds
    behind them."""
    by_category = Counter(e.category for e in failed)
    ops = Counter(n.get("context", {}).get("op")
                  for n in (e.context.get("node") for e in failed)
                  if n and n.get("context", {}).get("op"))
    return {"categories": dict(by_category), "ops": dict(ops)}


def _summary(compiled: list, failed: list) -> str:
    lines = [f"summary: {len(compiled)} compiled, {len(failed)} errors"]
    by_category = Counter(e.category for e in failed)
    for category, count in sorted(by_category.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {category}: {count}")
    # the vocabulary qwen4exp needs: the distinct IR node kinds and ops behind the errors
    kinds = Counter(n.get("kind") for n in (e.context.get("node") for e in failed) if n)
    if kinds:
        lines.append("  ir node kinds: " + ", ".join(f"{k}={v}" for k, v in kinds.most_common()))
    ops = Counter(n.get("context", {}).get("op")
                  for n in (e.context.get("node") for e in failed)
                  if n and n.get("context", {}).get("op"))
    if ops:
        lines.append("  op kinds: " + ", ".join(f"{k}={v}" for k, v in ops.most_common()))
    if compiled:
        # compiled entries are rule fragments ({"OPS": ...}, {"KEYS": ...}, ...)
        rules = Counter(key for fragment in compiled for key in fragment)
        lines.append("  compiled rules: " + ", ".join(f"{k}={v}" for k, v in rules.most_common()))
    return "\n".join(lines)