"""Stage ⑤: the compiler. Phase 1 is a stub -- the vocabulary is empty, so every IR node raises a
categorized error (design §7). The errors are the guide: they enumerate the vocabulary entries
qwen4exp needs, which Phase 2 adds one at a time.

Fail-fast by default; ``collect_errors`` continues past the first failure and reports all of them
(the sweep's mode). ``Skip`` nodes are recorded, never compiled, and never error.
"""

try:  # package context (tests, later phases); the worker imports these as top-level modules
    from . import errors
except ImportError:
    import errors


def compile_ir(nodes: list, collect_errors: bool = False) -> tuple:
    """Compile IR nodes to flow rules. Returns ``(compiled, failed)``.

    Phase 1: ``compiled`` is always empty (no vocabulary); ``failed`` holds one error per node that
    needs a rule, or stops at the first when ``collect_errors`` is false.
    """
    compiled, failed = [], []
    for node in nodes:
        if node["kind"] == "skip":
            continue  # recorded, not a rule
        try:
            rule = _emit(node)
        except errors.GenError as e:
            e.context["node"] = node
            if not collect_errors:
                raise
            failed.append(e)
            continue
        compiled.append(rule)
    return compiled, failed


def _emit(node: dict):
    """One IR node -> a flow rule. Phase 1: no vocabulary, so nothing is expressible."""
    raise errors.error_for_node(node)