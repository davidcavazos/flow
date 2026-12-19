"""Flow: a streaming inference engine. Load a checkpoint, run a prompt, print the answer.

The public API is the pipeline, in order::

    spec = flow.inspect(model_path)    # what the model is, from its file alone
    plan = spec.plan(settings)         # what it would cost, whether it fits, the args to run with
    model = plan.load()                # the loaded model (raises PlanError if it does not fit)
    answer, metrics = model.generate(prompt)

``Settings`` resolves the chain request > ``[models.NAME]`` > ``[flow]`` > model metadata >
flow defaults. ``ModelSpec``, ``ModelPlan`` and ``Metrics`` are dataclasses: JSON in and out
(``to_dict``/``from_dict``), human-readable rendering (``str``) for the CLI.

Importing flow touches nothing but the libraries. The patches every model shares
(:func:`install`) go on at the first load, so ``inspect`` and ``plan`` run unpatched.
"""

__version__ = "0.0.1"

from .engine import Metrics, Model, Unsupported
from .inspect import inspect
from .plan import ModelPlan, PlanError
from .settings import Settings, resolve
from .spec import ModelSpec

_installed = False


def install() -> None:
    """The process-wide patches, applied once -- called by :func:`flow.engine.load`.

    Idempotent and order-independent: each patch marks itself and re-applies only if the mark is
    missing. What lives here is model-independent surgery on the libraries (the prefix cache, mlx's
    memory accounting); per-model tree surgery -- expert stores, leaf swaps -- happens at the same
    place, where a resident model and a streaming model can coexist because the difference is in
    that model's tree, not in the process."""
    global _installed
    if _installed:
        return
    from .runtime import checkpoints
    checkpoints.install_hooks()
    _installed = True