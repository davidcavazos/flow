"""Load a GGUF: mlx-kquant reads the wire bytes, the name map places them, mlx-vlm's tree holds
them. The loader is not built yet -- the spec is, and ``tools/flow-poc.py`` runs this path."""

from flow.model import Model


def load(spec) -> Model:
    raise NotImplementedError("the gguf loader is not built yet (tools/flow-poc.py has the path)")
