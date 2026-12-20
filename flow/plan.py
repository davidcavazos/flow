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
        return engine.load(self.spec, self.settings, self.args)

    def explain(self) -> str:
        """What a run would do under these settings: the context, the memory it costs -- the main
        weights, what rides beside them, and the expert/context pool -- and the args it runs with.
        The settings-agnostic half is ``str(spec)``."""
        spec, settings = self.spec, self.settings
        values = settings.to_dict()
        dtype = spec.kv_dtype(settings.kv_bits)
        per_token = spec.kv_bytes_per_token(dtype, dtype)
        params = stream.pool_params(spec, values)
        set_size = stream.sizes(spec).get("expert", 0)
        cache_max = stream.expert_cache_max(spec, values)
        cache_min = stream.expert_budget(spec, values, self.max_context)
        batch = stream.prefill_batch(spec, values)
        plateau = stream.plateau(spec, values)
        resize_at = stream.resize_at(spec, values, params)
        policy = str(values.get("cache_for_prefill", Settings().cache_for_prefill))
        marks = max(1, int(values.get("checkpoints", Settings().checkpoints) or 0))
        per_expert = set_size / (spec.summary()["experts"] or 1)
        resident_experts = sum(spec.tensors[n].nbytes
                               for n, k in spec.resident_kinds.items() if k == "expert")
        # what rides beside the main weights, counted only when the settings load it
        side = []
        for name, size in (("vision", spec.vision.get("bytes", 0)
                            if stream.vision_loaded(spec, values) else 0),
                           ("mtp", spec.mtp.get("bytes", 0)
                            if stream.mtp_loaded(spec, values) else 0),
                           ("ngram", stream.ngram_budget(spec, values))):
            side.append(f"{human_bytes(size)} {name}" if size else f"{name} off")
        resident = max(spec.resident_bytes - spec.vision.get("bytes", 0)
                       - spec.mtp.get("bytes", 0), 0)
        pool, block = params["pool"], params["block"]
        rows = [log.line("plan", f"max_context {human_count(self.max_context)} "
                                 f"({self.max_context}), {human_bytes(per_token)}/tok "
                                 f"[{dtype}/{dtype}]"),
                _row(f"{human_bytes(resident)} resident, " + ", ".join(side))]
        rows.append(_row(f"{human_bytes(pool)} experts/context pool, {human_bytes(block)} blocks "
                         f"({human_count(block // per_token)} tokens)") if pool is not None
                      else _row("no pool -- no memory limit"))
        if set_size:
            rows.append(_row(f"experts {human_bytes(cache_max)} ({int(cache_max // per_expert)}) "
                             f"to {human_bytes(cache_min)} ({int(cache_min // per_expert)}) "
                             f"as context grows"))
        elif resident_experts:
            # the plan found experts and the codec gate kept them: they ride with the weights, which
            # is not the same as a dense model having none
            rows.append(_row(f"{human_bytes(resident_experts)} experts resident -- the checkpoint "
                             f"is not quantized, and the store serves codec bytes only"))
        else:
            rows.append(_row("no experts -- dense model"))
        checkpoint = stream.checkpoint_bytes(spec, values)
        rows.append(_row(f"checkpoints {human_bytes(checkpoint)} ({marks}), "
                         f"{human_bytes(checkpoint // marks)}/checkpoint"))
        split = (f"share {values.get('expert_cache_share')} -> {human_bytes(cache_max)} cache, "
                 if set_size else "")
        rows.append(_row(f"cache/chunk: {split}{batch}-token chunk "
                         f"({human_bytes(stream.prefill_act(spec, values))} of activations, "
                         f"{human_bytes(stream.act_per_token(spec))}/token)"))
        rows.append(_row(f"long-prompt resize: {policy}"
                         + _resize_tail(policy, resize_at, plateau)))
        rows.append(_row(f"prefill_read_ahead "
                         f"{int(values.get('prefill_read_ahead', Settings().prefill_read_ahead))}, "
                         f"{human_bytes(stream.staging_bytes(spec, values))} of staging buffers"))
        rows.append(log.line("args", _knobs(values, batch)))
        if self.reason:
            rows.append(self.reason)
        return "\n".join(rows)

    def to_dict(self) -> dict:
        return {"fits": self.fits, "cost": dict(self.cost), "budgets": dict(self.budgets),
                "context_size": self.context_size, "max_context": self.max_context,
                "args": dict(self.args), "reason": self.reason,
                "settings": self.settings.to_dict(),
                "model": str(self.spec.path)}

    def __str__(self) -> str:
        return self.explain()


# the knobs that reach mlx-vlm's generate, straight from settings -- a bit width of 16 is flow's
# spelling of an unquantized cache, and mlx-vlm wants that as no opinion at all. The template-only
# thinking settings (thinking_mode, reasoning_effort, preserve_thinking) are not here: generate
# drops them, and the chat surface hands them to the template.
_MXL_KNOBS = ("kv_bits", "kv_key_bits", "kv_value_bits", "kv_group_size", "kv_quant_scheme",
              "quantized_kv_start", "enable_thinking", "thinking_start_token",
              "thinking_end_token", "thinking_budget",
              "temperature", "top_p", "top_k", "min_p")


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
    budget = settings.budget_gb()
    limit = budget * 1e9 if budget else None
    fits = limit is None or (ctx > 0 and cost["total"] <= limit)
    reason = "" if fits else (
        f"does not fit: {human_bytes(cost['total'])} against a "
        f"{human_bytes(limit)} limit ({_breakdown(cost)})")
    return ModelPlan(spec=spec, settings=settings, fits=fits, cost=cost, budgets=budgets,
                     context_size=ctx, max_context=mx,
                     args=generate_args(spec, settings), reason=reason)


def _breakdown(cost: dict) -> str:
    return " + ".join(f"{k} {human_bytes(v)}" for k, v in cost.items() if k != "total")


def _row(text: str) -> str:
    """One indented line of the report."""
    return "        " + text


def _resize_tail(policy: str, at: int, plateau: int) -> str:
    """What the long-prompt resize policy resolves to."""
    if at and policy != "keep":
        return (f" -- drops to {human_bytes(plateau)} for a {human_count(at)}+ token prompt, "
                f"rebuilds after")
    return (" -- never pays for the resize" if policy == "auto"
            else f" -- forced, rebuilds to {human_bytes(plateau)}")


def _knobs(values: dict, batch: int) -> str:
    """The generate arguments the run will use. prefill_batch_size is derived when unset, so this
    shows the chunk that runs, not the one that was asked for."""
    resolved = {**values, "prefill_batch_size": batch}
    return ", ".join(f"{k} {int(v) if isinstance(v, float) and v.is_integer() else v}"
                     for k in ("temperature", "top_p", "top_k", "min_p", "seed", "max_tokens",
                               "prefill_batch_size", "kv_bits")
                     if (v := resolved.get(k)) is not None)


# the keys that ask mlx to quantize the cache, dropped together when it cannot
KV_QUANT_KEYS = ("kv_bits", "kv_key_bits", "kv_value_bits", "quantized_kv_start")


def quantized_kv(spec: ModelSpec, args: dict) -> dict:
    """``args`` without the quantization keys when mlx cannot quantize this cache: it groups along
    the head, so a head dimension that is no multiple of the group size stays at its own width."""
    if spec.kv_shape()[1] % int(args.get("kv_group_size") or 64):
        return {k: v for k, v in args.items() if k not in KV_QUANT_KEYS}
    return args


def generate_args(spec: ModelSpec, settings: Settings) -> dict:
    """The pre-made mlx-vlm generate kwargs: what the settings ask for, with the guards the model
    itself needs. Request-level overrides merge over this at generate time."""
    values = settings.to_dict()
    args = {key: values[key] for key in _MXL_KNOBS if values.get(key) is not None}
    # a bit width of 16 is flow's spelling of an unquantized cache; mlx-vlm wants that as no opinion
    args = {k: (None if k.endswith("_bits") and v == 16 else v) for k, v in args.items()}
    args["max_tokens"] = int(settings.max_tokens)
    args["max_kv_size"] = stream.context_size(spec, values)
    args["prefill_step_size"] = stream.prefill_batch(spec, values)
    return quantized_kv(spec, args)