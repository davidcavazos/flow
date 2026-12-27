"""Stage ⑤.5: the static pass over the vendored converter (§5.5 of the design).

Complements the trace: the AST gives the skeleton (which rules exist, keyed by name pattern and
hparam), the trace gives the semantics (which fire, with what params). Two indexes:

``index_add_x``     ``{(file, line): {method, hparams}}`` for every ``gguf_writer.add_X(...)`` call,
                    so a meta event attributes to the HF config keys it was built from -- the link
                    ``meta`` -> ``KEYS`` needs and the trace alone cannot carry.
``index_match_arms`` name-rule string literals (``name.endswith/startswith(...)``, ``re.search(...)``)
                    with their location -- the keys of the rename table.

Static only: no converter import, so it runs before and independent of the instrumented run.
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONVERSION = REPO_ROOT / "tests" / "models" / "llama.cpp" / "conversion"

# local names the converter binds to self.hparams before reading keys off them
_HPARAM_NAMES = frozenset({"hp", "hparams"})


def _relpath(path: Path) -> str:
    return f"conversion/{path.name}"


def _hparam_keys(node: ast.AST) -> list:
    """The HF config keys read inside an expression: ``hp["y"]``, ``hp.get("y")``,
    ``self.hparams[...]``, ``self.find_hparam([...])``."""
    keys = []
    for n in ast.walk(node):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) \
                and n.value.id in _HPARAM_NAMES and isinstance(n.slice, ast.Constant) \
                and isinstance(n.slice.value, str):
            keys.append(n.slice.value)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                and n.func.attr in ("get", "pop") and n.args \
                and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
            obj = n.func.value
            is_hparams = (isinstance(obj, ast.Name) and obj.id in _HPARAM_NAMES) or \
                (isinstance(obj, ast.Attribute) and obj.attr == "hparams")
            if is_hparams:
                keys.append(n.args[0].value)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                and n.func.attr == "find_hparam" and n.args \
                and isinstance(n.args[0], (ast.List, ast.Tuple)):
            keys.extend(e.value for e in n.args[0].elts if isinstance(e, ast.Constant))
    return keys


def _is_writer_add(node: ast.AST) -> bool:
    """``<obj>.gguf_writer.add_X(...)`` -- the semantic metadata writes, not the primitives."""
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("add_")
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "gguf_writer")


def _is_name_match(node: ast.AST) -> bool:
    """``name.endswith(...)``, ``name.startswith(...)``, ``re.search(...)``, ``re.match(...)``."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return False
    if node.func.attr in ("endswith", "startswith"):
        return True
    obj = node.func.value
    return (isinstance(obj, ast.Name) and obj.id == "re" and node.func.attr in ("search", "match"))


def _patterns(node: ast.AST) -> list:
    """The string literals a name-match call tests against (a bare string or a tuple of them)."""
    out = []
    for arg in ast.walk(node.args[0] if node.args else node):
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            out.append(arg.value)
    return out


def index_add_x() -> dict:
    """{(file, line): {"method", "hparams"}} for every gguf_writer.add_X call in conversion/."""
    out = {}
    for path in sorted(CONVERSION.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if _is_writer_add(node):
                out[(_relpath(path), node.lineno)] = {
                    "method": node.func.attr, "hparams": _hparam_keys(node)}
    return out


def index_match_arms() -> dict:
    """{(file, line): [patterns]} for the name-rule string literals in conversion/."""
    out = {}
    for path in sorted(CONVERSION.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if _is_name_match(node):
                patterns = _patterns(node)
                if patterns:
                    out.setdefault((_relpath(path), node.lineno), []).extend(patterns)
    return out


def lookup(index: dict, location: str):
    """Resolve a trace ``file:line`` location against an index built here."""
    file, _, line = location.rpartition(":")
    return index.get((file, int(line)) if line.isdigit() else (file, -1))