"""The error taxonomy (§7 of the design). One exception class per category.

Every error carries a ``category``, the converter ``location`` (file:line) that produced it, a
``context`` dict (tensor name, op kind, shapes, hparam, match arm -- whatever is known), and a
concrete ``action``: the one next step that resolves it. The catch-all :class:`UnknownRuleError`
guarantees no behavior is silently ignored: an IR node that fits no known category still errors.
"""


class GenError(Exception):
    """Base: a category, a converter location, context, and an action."""

    category = "GenError"

    def __init__(self, location: str | None, context: dict, action: str):
        self.location = location
        self.context = context
        self.action = action
        super().__init__(self._message())

    def _message(self) -> str:
        ctx = ", ".join(f"{k}={v!r}" for k, v in self.context.items())
        return f"[{self.category}] {self.location or '?'}  {ctx}"

    def to_dict(self) -> dict:
        return {"category": self.category, "location": self.location,
                "context": self.context, "action": self.action}


class UnknownTorchOp(GenError):
    """A dispatch op kind not in the vocabulary."""
    category = "UnknownTorchOp"


class UnknownWriterMethod(GenError):
    """An add_* writer method not in the vocabulary."""
    category = "UnknownWriterMethod"


class UnresolvableBranch(GenError):
    """Control flow depends on tensor values, not config/shapes."""
    category = "UnresolvableBranch"


class QuantOpaque(GenError):
    """A quant repack path is hit (nvfp4/mxfp4/fp8/gptq/bitnet)."""
    category = "QuantOpaque"


class HparamsMutation(GenError):
    """Hparams mutated outside the whitelisted set."""
    category = "HparamsMutation"


class CrossModelTarget(GenError):
    """Rule needs another model's vocab/config (--target-model-dir)."""
    category = "CrossModelTarget"


class StreamedProducer(GenError):
    """An add_tensor producer the compiler can't express."""
    category = "StreamedProducer"


class MissingShape(GenError):
    """The synthetic checkpoint couldn't provide a tensor shape."""
    category = "MissingShape"


class MissingFile(GenError):
    """Config/tokenizer/aux file absent."""
    category = "MissingFile"


class DerivationAmbiguous(GenError):
    """A sensitivity probe couldn't invert a config key."""
    category = "DerivationAmbiguous"


class ResidualRequired(GenError):
    """Rule is only expressible as custom code (declared, §9)."""
    category = "ResidualRequired"


class UnknownRuleError(GenError):
    """Catch-all: any unsupported IR node / behavior that fits no other category."""
    category = "UnknownRuleError"


# IR node kind -> the error it raises when the vocabulary has no entry for it
_BY_NODE_KIND = {
    "op": UnknownTorchOp,
    "split": UnknownTorchOp,
    "fuse": UnknownTorchOp,
    "meta": UnknownWriterMethod,
    "rename": UnknownRuleError,
    "suffix_append": UnknownRuleError,
    "layer_cond": UnknownRuleError,
    "derived": DerivationAmbiguous,
    "synth": UnknownRuleError,
    "force_dtype": UnknownRuleError,
    "streamed": StreamedProducer,
}


def error_for_node(node: dict) -> GenError:
    """The error for an unsupported IR node, categorized by its kind."""
    cls = _BY_NODE_KIND.get(node.get("kind"), UnknownRuleError)
    return cls(node.get("location"), dict(node.get("context", {})),
               _action(node, cls))


def _action(node: dict, cls: type) -> str:
    kind = node.get("kind")
    if cls is UnknownTorchOp:
        return (f"add a vocabulary entry for op {node.get('context', {}).get('op')!r} "
                f"(IR kind {kind!r}), or declare a custom rule (--emit-custom)")
    if cls is UnknownWriterMethod:
        return (f"add a vocabulary entry for writer method "
                f"{node.get('context', {}).get('method')!r} (IR kind {kind!r})")
    if cls is StreamedProducer:
        return "express this streamed producer as a rule, or declare a custom rule (--emit-custom)"
    if cls is DerivationAmbiguous:
        return "invert the config-key dependency by hand, or declare a custom DERIVED lambda"
    return f"add a category or vocabulary entry for this node (IR kind {kind!r})"