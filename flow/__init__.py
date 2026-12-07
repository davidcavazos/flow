"""Flow: a streaming inference engine. Load a checkpoint, run a prompt, print the answer.

The public API is the pipeline, in order::

    flow.install()                     # process-wide setup, idempotent; runs on import
    spec = flow.inspect(model_path)    # what the model is, from its file alone
    plan = spec.plan(settings)         # what it would cost, whether it fits, the args to run with
    model = plan.load()                # the loaded model (raises PlanError if it does not fit)
    answer, metrics = model.generate(prompt)

``Settings`` resolves the chain request > ``[models.NAME]`` > ``[flow]`` > model metadata >
flow defaults. ``ModelSpec``, ``ModelPlan`` and ``Metrics`` are dataclasses: JSON in and out
(``to_dict``/``from_dict``), human-readable rendering (``str``) for the CLI.

``FLOW_NO_INSTALL=1`` skips the automatic :func:`install` -- for tests and for callers who want
to control the import order themselves; in that mode ``install()`` is the caller's to run.
"""

import os

__version__ = "0.0.1"

from .engine import Metrics, Model, Unsupported
from .inspect import inspect
from .plan import ModelPlan, PlanError
from .settings import Settings, resolve
from .spec import ModelSpec

_installed = False


def install() -> None:
    """Process-wide setup: the patches every model in this process shares, applied once.

    Idempotent and order-independent -- each patch marks itself and re-applies only if the mark
    is missing, so ``import flow`` works before or after ``import mlx_vlm``, twice, or from two
    threads. What lives here is model-independent surgery on the libraries (the prefix cache,
    mlx's memory accounting); per-model tree surgery -- expert stores, leaf swaps -- happens at
    ``plan.load()``, where a resident model and a streaming model can coexist because the
    difference is in that model's tree, not in the process."""
    global _installed
    if _installed:
        return
    from .runtime import checkpoints
    checkpoints.install_hooks()
    _installed = True


if not os.environ.get("FLOW_NO_INSTALL"):
    install()