"""The mlx-vlm boundary: nothing outside ``flow/server/mlx.py`` may reach into mlx-vlm's private
or server-internal surface.

Two rules, both mechanical:

1. no import of an underscore-prefixed name from ``mlx_vlm`` outside ``flow/server/mlx.py``;
2. no import from ``mlx_vlm.server`` or ``mlx_vlm.tools`` outside ``flow/server/mlx.py`` -- those
   are the modules that move between versions; their public names are re-exported by
   ``flow.server.mlx`` precisely so this test can hold.

The vendored adaptations (the thinking splitter, the request normalization, the tool-parser
routing) live in ``flow/server/`` and carry their provenance; they reach mlx-vlm only through
public names or through the chokepoint.
"""

import ast
from pathlib import Path

FLOW = Path(__file__).resolve().parent.parent / "flow"
CHOKEPOINT = FLOW / "server" / "mlx.py"


def _imports(tree):
    """(module, [names]) for every import in the file."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((a.name, []) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.append((node.module or "", [a.name for a in node.names]))
    return out


def _offenders(path):
    """The imports in one file that break the rules, as strings."""
    bad = []
    for module, names in _imports(ast.parse(path.read_text())):
        if module == "mlx_vlm" or module.startswith("mlx_vlm."):
            private = [n for n in names if n.startswith("_")]
            internal = module.startswith("mlx_vlm.server") or module.startswith("mlx_vlm.tools")
            if private:
                bad.append(f"{module}: {', '.join(private)}")
            if internal:
                bad.append(f"{module} (server-internal module)")
    return bad


def test_no_private_mlx_vlm_imports_outside_the_chokepoint():
    offenders = {}
    for path in sorted(FLOW.rglob("*.py")):
        if path == CHOKEPOINT:
            continue
        bad = _offenders(path)
        if bad:
            offenders[str(path.relative_to(FLOW.parent))] = bad
    assert not offenders, "private mlx-vlm surface outside flow/server/mlx.py: " + repr(offenders)


def test_the_chokepoint_covers_the_parsing_surface():
    """The names the server needs must come through the chokepoint."""
    from flow.server import mlx
    for name in mlx.__all__:
        assert hasattr(mlx, name), f"flow.server.mlx does not export {name}"