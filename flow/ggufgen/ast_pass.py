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
GGUF_WRITER = REPO_ROOT / "tests" / "models" / "llama.cpp" / "gguf-py" / "gguf" / "gguf_writer.py"
GGUF_CONSTANTS = REPO_ROOT / "tests" / "models" / "llama.cpp" / "gguf-py" / "gguf" / "constants.py"

# local names the converter binds to self.hparams before reading keys off them
_HPARAM_NAMES = frozenset({"hp", "hparams"})


def _relpath(path: Path) -> str:
    return f"conversion/{path.name}"


def _is_hparams(node) -> bool:
    """``hp`` / ``hparams`` (a local bound to self.hparams) or ``self.hparams``."""
    return (isinstance(node, ast.Name) and node.id in _HPARAM_NAMES) or \
        (isinstance(node, ast.Attribute) and node.attr == "hparams")


def _direct_key(arg, var_keys: dict | None = None, hparam_keys=None):
    """The one HF config key an ``add_X`` value reads *directly* -- a bare ``hp["y"]`` /
    ``hp.get("y")`` / ``find_hparam([...])``, or a local bound to one of those. ``find_hparam``
    reads the first candidate the config actually has, so with ``hparam_keys`` (the config's keys)
    we take the first candidate present; without it, the first candidate (the primary name leads).
    Anything wrapped in arithmetic (``rope_dim * partial_rotary_factor``) is not a direct lookup and
    yields None: it is a DERIVED key (§6.2), not KEYS."""
    var_keys = var_keys or {}
    if isinstance(arg, ast.Name):
        keys = var_keys.get(arg.id)
        return keys[0] if keys and len(keys) == 1 else None
    if isinstance(arg, ast.Subscript) and _is_hparams(arg.value) \
            and isinstance(arg.slice, ast.Constant) and isinstance(arg.slice.value, str):
        return arg.slice.value
    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute):
        obj = arg.func.value
        if arg.func.attr in ("get", "pop") and arg.args \
                and isinstance(arg.args[0], ast.Constant) and isinstance(arg.args[0].value, str) \
                and _is_hparams(obj):
            return arg.args[0].value
        if arg.func.attr == "find_hparam" and arg.args \
                and isinstance(arg.args[0], (ast.List, ast.Tuple)) and arg.args[0].elts \
                and isinstance(arg.args[0].elts[0], ast.Constant):
            candidates = [e.value for e in arg.args[0].elts if isinstance(e, ast.Constant)]
            if hparam_keys is not None:
                return next((c for c in candidates if c in hparam_keys), None)
            return candidates[0]
    return None


def _var_keys(func: ast.AST, hparam_keys=None) -> dict:
    """Within a function, the locals bound to exactly one hparam key (``var = hp["x"]``,
    ``var := self.find_hparam(["x"])`` -- Assign and walrus)."""
    out = {}
    for n in ast.walk(func):
        target = value = None
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            target, value = n.targets[0], n.value
        elif isinstance(n, ast.NamedExpr):
            target, value = n.target, n.value
        if target is not None and isinstance(target, ast.Name):
            key = _direct_key(value, hparam_keys=hparam_keys)
            if key:
                out[target.id] = [key]
    return out


def _expr_of(node, env: dict, loop_var: str | None = None):
    """An AST value node -> an expression IR: ``("var", hparam)`` / ``("const", v)`` /
    ``("bin", opname, l, r)`` / ``("listcomp", elt, hparam)`` / ``("opaque",)``. A local resolves
    through ``env`` (built by :func:`_expr_env`); inside a comprehension the loop variable is
    ``("loopvar",)``. Anything not a plain hparam read / constant / binary op / simple list comp is
    opaque -- the symbolic inverter (§6.2) only works on the clean arithmetic, and opaque is its
    stop signal."""
    if isinstance(node, ast.Constant):
        return ("const", node.value)
    if isinstance(node, ast.Name):
        if loop_var is not None and node.id == loop_var:
            return ("loopvar",)
        return env.get(node.id, ("opaque",))
    if isinstance(node, ast.Subscript) and _is_hparams(node.value) \
            and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        return ("var", node.slice.value)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr in ("get", "pop") and node.args \
            and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) \
            and _is_hparams(node.func.value):
        return ("var", node.args[0].value)
    if isinstance(node, ast.BinOp):
        left, right = _expr_of(node.left, env, loop_var), _expr_of(node.right, env, loop_var)
        if left[0] != "opaque" and right[0] != "opaque":
            return ("bin", type(node.op).__name__, left, right)
    if isinstance(node, ast.ListComp) and len(node.generators) == 1:
        return _listcomp(node, env)
    return ("opaque",)


def _listcomp(node, env):
    """``[elt for var in hparam (or [])]`` -> ``("listcomp", elt, hparam)``; the loop var is a
    binder (``("loopvar",)``), the iterated source must be a single hparam read."""
    gen = node.generators[0]
    if not isinstance(gen.target, ast.Name):
        return ("opaque",)
    it = _iter_var(gen.iter, env)
    if it is None:
        return ("opaque",)
    elt = _expr_of(node.elt, env, loop_var=gen.target.id)
    return ("listcomp", elt, it) if elt[0] != "opaque" else ("opaque",)


def _iter_var(node, env):
    """The hparam a comprehension iterates over, unwrapping a trailing ``or []``."""
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        for v in node.values:
            r = _expr_of(v, env)
            if r[0] == "var":
                return r[1]
        return None
    r = _expr_of(node, env)
    return r[1] if r[0] == "var" else None


def _expr_env(func: ast.AST) -> dict:
    """Locals bound to an expression IR, in source order (a local may reference an earlier one)."""
    env: dict = {}
    assigns = [n for n in ast.walk(func)
               if (isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name))
               or (isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name))]
    for n in sorted(assigns, key=lambda n: n.lineno):
        target = n.targets[0] if isinstance(n, ast.Assign) else n.target
        env[target.id] = _expr_of(n.value, env)
    return env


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


def index_add_x(hparam_keys=None) -> dict:
    """{(file, line): {"method", "hparams"}} for every gguf_writer.add_X call in conversion/. With
    ``hparam_keys`` (the config's keys), a ``find_hparam`` resolves to the candidate the config
    actually has rather than blindly the first."""
    out = {}
    for path in sorted(CONVERSION.glob("*.py")):
        tree = ast.parse(path.read_text())
        for func in ast.walk(tree):
            if not isinstance(func, ast.FunctionDef):
                continue
            var_keys = _var_keys(func, hparam_keys)
            env = _expr_env(func)
            for node in ast.walk(func):
                if _is_writer_add(node):
                    key = _direct_key(node.args[0], var_keys, hparam_keys) if node.args else None
                    expr = _expr_of(node.args[0], env) if node.args else ("opaque",)
                    out[(_relpath(path), node.lineno)] = {
                        "method": node.func.attr, "hparams": [key] if key else [], "expr": expr}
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


def _keys_constants() -> dict:
    """{"A.B[.C]": "{arch}.suffix"} for the keys in constants.py's Keys class, at any nesting
    depth (``Keys.Attention.Indexer.HEAD_COUNT`` -> ``"Attention.Indexer.HEAD_COUNT"``)."""
    out = {}

    def walk(cls, prefix):
        for sub in cls.body:
            if isinstance(sub, ast.ClassDef):
                walk(sub, f"{prefix}{sub.name}.")
            elif (isinstance(sub, ast.Assign) and len(sub.targets) == 1
                    and isinstance(sub.targets[0], ast.Name)
                    and isinstance(sub.value, ast.Constant)
                    and isinstance(sub.value.value, str)):
                out[f"{prefix}{sub.targets[0].id}"] = sub.value.value

    for node in ast.walk(ast.parse(GGUF_CONSTANTS.read_text())):
        if isinstance(node, ast.ClassDef) and node.name == "Keys":
            walk(node, "")
    return out


def _keys_path(node):
    """An Attribute chain rooted at the name ``Keys`` -> "A.B[.C...]", else None."""
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name) and cur.id == "Keys":
        return ".".join(reversed(parts))
    return None


def index_writer_keys() -> dict:
    """{writer method: GGUF key suffix} -- each ``add_X`` writes ``Keys.A.B[.C]`` = ``{arch}.suffix``,
    and flow's KEYS values are that suffix. The link a meta node needs to become a KEYS entry."""
    constants = _keys_constants()
    out = {}
    for node in ast.walk(ast.parse(GGUF_WRITER.read_text())):
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith("add_"):
            continue
        for ref in ast.walk(node):
            path = _keys_path(ref)
            key = constants.get(path) if path else None
            if key:
                out[node.name] = key.removeprefix("{arch}.")
                break
    return out


def lookup(index: dict, location: str):
    """Resolve a trace ``file:line`` location against an index built here."""
    file, _, line = location.rpartition(":")
    return index.get((file, int(line)) if line.isdigit() else (file, -1))