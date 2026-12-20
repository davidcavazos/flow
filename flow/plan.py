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
        weights, vision, MTP, the n-gram cache, and the expert/context pool with the block it
        shrinks by -- and the args it runs with. The settings-agnostic half is ``str(spec)``."""
        spec, settings = self.spec, self.settings
        values = settings.to_dict()
        dtype = spec.kv_dtype(settings.kv_bits)
        per_token = spec.kv_bytes_per_token(dtype, dtype)

        # the fixed overhead, broken out: the main weights, then what rides beside them -- vision
        # and MTP counted only when the settings load them
        vision_all, mtp_all = spec.vision.get("bytes", 0), spec.mtp.get("bytes", 0)
        resident = max(spec.resident_bytes - vision_all - mtp_all, 0)
        vision = vision_all if stream.vision_loaded(spec, values) else 0
        mtp = mtp_all if stream.mtp_loaded(spec, values) else 0
        ngram = stream.ngram_budget(spec, values)

        out = [log.line("plan", f"max_context {human_count(self.max_context)} "
                                f"({self.max_context}), {human_bytes(per_token)}/tok "
                                f"[{dtype}/{dtype}]"),
               f"        {human_bytes(resident)} resident, "
               f"{f'{human_bytes(vision)} vision' if vision else 'vision off'}, "
               f"{f'{human_bytes(mtp)} mtp' if mtp else 'mtp off'}, "
               f"{f'{human_bytes(ngram)} ngram' if ngram else 'no ngram'}"]

        # the expert/context pool: what the expert cache and the KV share, and the block it shrinks by
        pool, block = stream.pool(spec, values), stream.block_bytes(values)
        if pool is None:
            out.append("        no pool -- no memory limit")
        else:
            tokens = block // per_token if per_token else 0
            out.append(f"        {human_bytes(pool)} experts/context pool, "
                       f"{human_bytes(block)} blocks ({human_count(tokens)} tokens)")

        # the expert cache: the most and the least it holds, as the context grows
        set_size = stream.sizes(spec).get("expert", 0)
        resident_experts = sum(spec.tensors[n].nbytes
                               for n, k in spec.resident_kinds.items() if k == "expert")
        if set_size:
            e_max = stream.expert_cache_max(spec, values)
            e_min = stream.expert_budget(spec, values, self.max_context)
            per_expert = set_size / (spec.summary()["experts"] or 1)
            out.append(f"        experts {human_bytes(e_max)} ({int(e_max // per_expert)}) to "
                       f"{human_bytes(e_min)} ({int(e_min // per_expert)}) as context grows")
        elif resident_experts:
            # the plan found experts and the codec gate kept them: they ride with the weights, which
            # is not the same as a dense model having none
            out.append(f"        {human_bytes(resident_experts)} experts resident -- the "
                       f"checkpoint is not quantized, and the store serves codec bytes only")
        else:
            out.append("        no experts -- dense model")

        chk = stream.checkpoint_bytes(spec, values)
        marks = max(1, int(values.get("checkpoints", Settings().checkpoints) or 0))
        out.append(f"        checkpoints {human_bytes(chk)} ({marks}), "
                   f"{human_bytes(chk // marks)}/checkpoint")

        # the cache and the chunk split one room, so the plan states the split and what it produces:
        # the share asked for, the cache and chunk it resolves to, and the policy a long prompt runs
        # under. The chunk is per turn, so the batch a turn actually used is in its own report.
        act = stream.prefill_act(spec, values)
        batch = stream.prefill_batch(spec, values)
        split = (f"share {values.get('expert_cache_share')} -> {human_bytes(e_max)} cache, "
                 if set_size else "")          # a dense model has no cache to split off
        out.append(f"        cache/chunk: {split}{batch}-token chunk "
                   f"({human_bytes(act)} of activations, "
                   f"{human_bytes(stream.act_per_token(spec))}/token)")
        plateau = stream.plateau(spec, values)
        policy = str(values.get("cache_for_prefill", Settings().cache_for_prefill))
        at = stream.resize_at(spec, values, stream.pool_params(spec, values))
        out.append(f"        long-prompt resize: {policy}" + (
            f" -- drops to {human_bytes(plateau)} for a {human_count(at)}+ token prompt, "
            f"rebuilds after" if at and policy != "keep" else
            (" -- never pays for the resize" if policy == "auto" else
             f" -- forced, rebuilds to {human_bytes(plateau)}")))
        # and the read-ahead pipeline stages a buffer per read kept in flight, out of the same pool
        ahead = int(values.get("prefill_read_ahead", Settings().prefill_read_ahead))
        stage = stream.staging_bytes(spec, values)
        out.append(f"        prefill_read_ahead {ahead}, {human_bytes(stage)} of staging buffers")

        # prefill_batch_size is derived when unset, so the plan shows the resolved chunk the run
        # will use, not just what was asked for
        resolved = {**values, "prefill_batch_size": stream.prefill_batch(spec, values)}
        knobs = ", ".join(f"{k} {int(v) if isinstance(v, float) and v.is_integer() else v}"
                          for k in ("temperature", "top_p", "top_k", "min_p", "seed",
                                    "max_tokens", "prefill_batch_size", "kv_bits")
                          if (v := resolved.get(k)) is not None)
        out.append(log.line("args", knobs))
        if self.reason:
            out.append(self.reason)
        return "\n".join(out)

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