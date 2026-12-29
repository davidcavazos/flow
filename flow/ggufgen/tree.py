"""Weightless mlx-vlm tree inspection for the generator.

The converter worker keeps flow out of its process. These functions import mlx-vlm directly and
build graph-only skeletons; no checkpoint weights are loaded.
"""

import ast
import copy
import dataclasses
import importlib
import inspect as inspect_module
import textwrap

_SECTIONS = ["text", "vision", "perceiver", "projector", "audio"]


def _paths(model):
    from mlx.utils import tree_flatten
    return {path: list(value.shape) for path, value in tree_flatten(model.parameters())}


def _build(config: dict, model_type: str):
    """Build the module, graph-only model, and normalized text config together."""
    mod = importlib.import_module(f"mlx_vlm.models.{model_type}")
    if hasattr(mod, "TextConfig") and hasattr(mod, "VisionConfig"):
        nested = {
            "model_type": model_type,
            "text_config": mod.TextConfig.from_dict(config.get("text_config") or config),
            "vision_config": mod.VisionConfig.from_dict(config.get("vision_config") or {}),
        }
    else:
        nested = {**config, "text_config": config, "vision_config": {}}
    built = mod.ModelConfig.from_dict(dict(nested))
    if hasattr(mod, "TextConfig"):
        model = mod.Model(built)
        text = built.text_config
    else:
        from mlx_vlm.utils import update_module_configs
        model = mod.Model(update_module_configs(built, mod, dict(nested), _SECTIONS))
        text = getattr(built, "text_config", built)
    return mod, model, text


def _attribute(node):
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
            and node.value.id == "self":
        return node.attr
    return None


def _calls_super(parsed) -> bool:
    for node in ast.walk(parsed):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) \
                or node.func.attr != "__post_init__":
            continue
        owner = node.func.value
        if isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name) \
                and owner.func.id == "super":
            return True
    return False


def _required_constants(cls) -> dict:
    """Read exact ``self.field != constant -> raise`` guards from tree validation.

    Only top-level guards with an immediately raising body are considered. An ``or`` chain is
    safe because every disjunct must be false for construction to succeed; nested or conditional
    guards are deliberately ignored. Explicit ``super().__post_init__`` chains are followed, but
    an override that does not call its base is not assumed to inherit its guards.
    """
    found = {}
    klass = cls
    while klass is not None:
        method = klass.__dict__.get("__post_init__")
        if method is None:
            klass = klass.__base__
            continue
        try:
            source = textwrap.dedent(inspect_module.getsource(method))
            parsed = ast.parse(source)
        except (OSError, TypeError, SyntaxError):
            return {}
        body = parsed.body[0].body if len(parsed.body) == 1 \
            and isinstance(parsed.body[0], ast.FunctionDef) else parsed.body
        for statement in body:
            if not isinstance(statement, ast.If) or len(statement.body) != 1 \
                    or not isinstance(statement.body[0], ast.Raise):
                continue
            conditions = statement.test.values if isinstance(statement.test, ast.BoolOp) \
                and isinstance(statement.test.op, ast.Or) else [statement.test]
            for condition in conditions:
                if not isinstance(condition, ast.Compare) or len(condition.ops) != 1 \
                        or not isinstance(condition.ops[0], ast.NotEq):
                    continue
                left, right = condition.left, condition.comparators[0]
                field = _attribute(left)
                constant = right
                if field is None:
                    field, constant = _attribute(right), left
                if field is None or not isinstance(constant, ast.Constant) \
                        or constant.value is None \
                        or type(constant.value) not in (bool, int, str, float):
                    continue
                found.setdefault(field, set()).add(constant.value)
        if not _calls_super(parsed):
            break
        klass = klass.__base__
    return {field: next(iter(values)) for field, values in found.items() if len(values) == 1}


def _invariant_defaults(text) -> dict:
    """Return values required by exact tree guards, after constructing the config to validate them.

    A dataclass default alone is not evidence: another module can override it, and a checkpoint
    can choose a different value. Dependent structural lists are removed during validation so an
    old fixed list cannot create a false guard. Mutable/default-factory values and ``None`` are not
    inferred from the dataclass; only an explicit validation constant is emitted.
    """
    if not dataclasses.is_dataclass(text):
        return {}
    cls = type(text)
    try:
        fields = dataclasses.fields(cls)
        base = copy.deepcopy(text.to_dict() if hasattr(text, "to_dict") else dict(vars(text)))
    except (TypeError, ValueError):
        return {}
    required = _required_constants(cls)
    out = {}
    for field in fields:
        if field.name == "model_type" or field.name not in required:
            continue
        value = required[field.name]
        params = copy.deepcopy(base)
        params.pop("layer_types", None)
        params.pop("ple_layer_ids", None)
        params[field.name] = value
        try:
            if isinstance(cls.from_dict(params), cls):
                out[field.name] = value
        except Exception:
            continue
    return out


def inspect(config: dict, model_type: str) -> dict:
    """Return tree paths and tree-validated invariant defaults in one skeleton build."""
    _mod, model, text = _build(config, model_type)
    return {"paths": _paths(model), "defaults": _invariant_defaults(text)}


def skeleton(config: dict, model_type: str) -> dict:
    """Return ``{parameter path: shape}`` for the target tree, or raise if it cannot be built."""
    return inspect(config, model_type)["paths"]


def drafter(config: dict) -> dict:
    """Return the MTP drafter's ``{parameter path: shape}``, or ``{}`` when it has no MTP head."""
    from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter
    from mlx_vlm.utils import get_model_and_args

    splitter = get_mtp_splitter(source_config=config)
    if splitter is None:
        return {}
    text = splitter.read_text_config(config)
    draft = {
        "model_type": splitter.output_model_type,
        "text_config": text,
        "block_size": splitter.depth(text) + splitter.block_size_extra,
        "tie_word_embeddings": bool(text.get(
            "tie_word_embeddings", splitter.tie_word_embeddings_default)),
    }
    draft.update(splitter.extra_config(text))
    arch, _ = get_model_and_args(draft)
    return _paths(arch.Model(arch.ModelConfig.from_dict(draft)))
