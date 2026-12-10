"""The plan: what a run would cost, whether it fits, and the exact arguments it runs with.

``spec.plan(settings)`` is where the decisions live -- the budget clamps, the memory ledger, the
context size, the support verdict -- and the result is data: a :class:`ModelPlan` that renders
itself, serializes, and loads. Nothing here mutates anything; ``plan.load()`` is the one sanctioned
side effect, and it refuses a plan that does not fit rather than trying.

The budget rules are :mod:`flow.runtime.stream`'s (the stores, the ledger and ``flow inspect`` all
read the same clamps, so the four cannot disagree); this module applies them and states the result.
"""

from dataclasses import dataclass, field
from typing import Optional

from . import log
from .runtime import stream
from .settings import Settings
from .spec import ModelSpec
from .util import human_bytes, human_count


class PlanError(RuntimeError):
    """The plan was rejected -- unsupported, or it does not fit. Carries the breakdown."""

    def __init__(self, plan: "ModelPlan"):
        self.plan = plan
        super().__init__(plan.reason or "the plan does not fit")


@dataclass
class ModelPlan:
    """What loading this model would cost, and the arguments to run it with."""

    spec: ModelSpec
    settings: Settings
    fits: bool
    cost: dict                                   # {"weights", "arenas", "kv", "total"}, bytes
    budgets: dict = field(default_factory=dict)  # {kind: bytes} -- the clamped store budgets
    context_size: int = 0                        # the context this run uses, resolved
    max_context: int = 0                         # the largest context the budget allows
    args: dict = field(default_factory=dict)     # the pre-made mlx-vlm generate kwargs
    reason: str = ""                             # why it does not fit, when it does not

    def load(self):
        """The loaded model -- raises :class:`PlanError` when the plan does not fit. The memory
        limit is set here, before anything allocates."""
        if not self.fits:
            raise PlanError(self)
        from . import engine
        return engine.load(self.spec, self.settings)

    def explain(self) -> str:
        """What a run would do under these settings: the context it uses, the memory it costs,
        and the args it runs with. The settings-agnostic half is ``spec.explain()``."""
        spec, settings, cost = self.spec, self.settings, self.cost
        dtype = spec.kv_dtype(settings.kv_bits)
        per_token = spec.kv_bytes_per_token(dtype, dtype)
        out = [f"plan:    max_context {human_count(self.max_context)} ({self.max_context}), "
               f"context_size {self.context_size}",
               f"         kv {dtype}/{dtype} at {human_bytes(per_token)}/token"]
        parts = [f"{human_bytes(cost['weights'])} resident"]
        for kind, cache_bytes in self._caches().items():
            if cache_bytes > 0:
                parts.append(f"{human_bytes(cache_bytes)} {kind}")
        if settings.memory_limit_gb:
            limit = settings.memory_limit_gb * 1e9
            out.append(f"         load {human_bytes(cost['total'])} of "
                       f"{human_bytes(limit)} ({100 * cost['total'] // int(limit)}%)")
        else:
            out.append(f"         load {human_bytes(cost['total'])} (no limit)")
        out.append("         " + " + ".join(parts))
        values = settings.to_dict()
        knobs = ", ".join(f"{k} {int(v) if isinstance(v, float) and v.is_integer() else v}"
                          for k in ("temperature", "top_p", "top_k", "min_p", "seed",
                                    "max_tokens", "batch_size", "kv_bits")
                          if (v := values.get(k)) is not None)
        out.append(f"args:    {knobs}")
        if self.reason:
            out.append(self.reason)
        return "\n".join(out)

    def _caches(self) -> dict:
        """What the stores cost under this plan's clamps -- nothing for a kind that ends up
        resident, because the resident set already counts it."""
        return stream.caches(self.spec, self.settings.to_dict())

    def to_dict(self) -> dict:
        return {"fits": self.fits, "cost": dict(self.cost), "budgets": dict(self.budgets),
                "context_size": self.context_size, "max_context": self.max_context,
                "args": dict(self.args), "reason": self.reason,
                "settings": self.settings.to_dict(),
                "model": str(self.spec.path)}

    def __str__(self) -> str:
        return self.explain()


# the knobs that reach mlx-vlm's generate, straight from settings -- a bit width of 16 is flow's
# spelling of an unquantized cache, and mlx-vlm wants that as no opinion at all
_MXL_KNOBS = ("kv_bits", "kv_key_bits", "kv_value_bits", "kv_group_size", "kv_quant_scheme",
              "quantized_kv_start", "enable_thinking", "thinking_start_token",
              "thinking_end_token", "thinking_mode", "thinking_budget", "preserve_thinking",
              "reasoning_effort", "temperature", "top_p", "top_k", "min_p")


def build(spec: ModelSpec, settings: Optional[Settings] = None) -> ModelPlan:
    """The whole decision, from the spec and the settings alone -- nothing is loaded."""
    settings = settings or Settings()
    values = settings.to_dict()
    if not spec.supported:
        return ModelPlan(spec=spec, settings=settings, fits=False,
                         cost={"weights": 0, "arenas": 0, "kv": 0, "total": 0},
                         reason="not supported: " + "; ".join(spec.gaps or ["no reason given"]))
    mx = stream.max_context(spec, values)
    ctx = stream.context_size(spec, values)
    if settings.context_size and settings.context_size > mx:
        log.warning(f"context_size {settings.context_size} exceeds max_context {mx}, "
                    f"clamped to {ctx}")
    cost = stream.cost(spec, values)
    budgets = stream.budgets(spec, values)
    limit = settings.memory_limit_gb * 1e9 if settings.memory_limit_gb else None
    fits = limit is None or (ctx > 0 and cost["total"] <= limit)
    reason = "" if fits else (
        f"does not fit: {human_bytes(cost['total'])} against a "
        f"{human_bytes(limit)} limit ({_breakdown(cost)})")
    return ModelPlan(spec=spec, settings=settings, fits=fits, cost=cost, budgets=budgets,
                     context_size=ctx, max_context=mx,
                     args=generate_args(spec, settings), reason=reason)


def _breakdown(cost: dict) -> str:
    return " + ".join(f"{k} {human_bytes(v)}" for k, v in cost.items() if k != "total")


def generate_args(spec: ModelSpec, settings: Settings) -> dict:
    """The pre-made mlx-vlm generate kwargs: what the settings ask for, with the guards the model
    itself needs. Request-level overrides merge over this at generate time."""
    values = settings.to_dict()
    args = {key: values[key] for key in _MXL_KNOBS if values.get(key) is not None}
    # a bit width of 16 is flow's spelling of an unquantized cache; mlx-vlm wants that as no
    # opinion at all -- the key stays, with a None value, the way the old path passed it
    args = {k: (None if k.endswith("_bits") and v == 16 else v) for k, v in args.items()}
    args["max_tokens"] = int(settings.max_tokens)
    args["max_kv_size"] = stream.context_size(spec, values)
    args["prefill_step_size"] = int(settings.batch_size)
    # mlx quantizes the KV cache in groups along the head, so a head dimension that is no
    # multiple of the group size cannot be quantized -- the cache stays at its own width
    if spec.kv_shape()[1] % int(values.get("kv_group_size") or 64):
        for key in ("kv_bits", "kv_key_bits", "kv_value_bits", "quantized_kv_start"):
            args.pop(key, None)
    return args