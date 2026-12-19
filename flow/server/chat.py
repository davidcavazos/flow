"""The request side, as pure transformations: what a request asks for, as prompts and generate
kwargs. Nothing here touches a model, a device or the network. The message normalization is
:mod:`flow.chat`, shared with ``flow run``.
"""

from typing import Optional

from transformers import PreTrainedTokenizerFast

from flow.chat import normalize, render
from flow.settings import Settings

from . import tools
from .mlx import (ChatRequest, ThinkingAwareLogitsProcessor,
                  build_json_schema_logits_processor)

# the OpenAI request fields that map straight onto mlx-vlm's generate kwargs
GEN_FIELDS = ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
              "repetition_context_size", "presence_penalty", "presence_context_size",
              "frequency_penalty", "frequency_context_size", "enable_thinking",
              "thinking_budget", "thinking_start_token", "thinking_end_token")


def kwargs_of(request: ChatRequest) -> dict:
    """The extra fields a client sends alongside the schema -- ``chat_template_kwargs`` reaches
    both the template and the generation arguments."""
    return getattr(request, "chat_template_kwargs", None) or {}


def prompt_of_request(tokenizer, request: ChatRequest, settings: Settings) -> str:
    """The rendered prompt for this request: its ``tool_choice`` decides which tools the template
    sees, and what it sent in ``chat_template_kwargs`` and ``reasoning_effort`` wins over the
    settings."""
    messages, chosen = tools.choice(request.messages, request.tools,
                                    getattr(request, "tool_choice", None))
    effort = getattr(request, "reasoning_effort", None)
    return prompt_of(tokenizer, messages, chosen, settings,
                     {**kwargs_of(request), **({"reasoning_effort": effort} if effort else {})})


def prompt_of(tokenizer, messages: list, tools, settings: Settings,
              extra: Optional[dict] = None) -> str:
    """The rendered prompt: the request's own template settings (``extra``) win over the ones the
    settings file, the command line or the model's default supply."""
    return render(tokenizer, messages, tools, settings, extra)


def structured(tokenizer, request: ChatRequest, settings: Settings) -> dict:
    """``logits_processors`` that hold the answer to ``response_format``, or ``{}`` when the request
    did not ask. Adapted from mlx-vlm 0.8.3 (``server/request_normalization.py``): the grammar
    constrains the answer and not the thinking, so a run that thinks gets it wrapped to start once
    the thinking block closes."""
    schema = schema_of(getattr(request, "response_format", None))
    if schema is None:
        return {}
    # llguidance wants a fast tokenizer; flow's wraps a tokenizers.Tokenizer, which is what it holds
    backend = PreTrainedTokenizerFast(tokenizer_object=getattr(tokenizer, "tok", tokenizer))
    processor = build_json_schema_logits_processor(backend, schema)
    if thinks(request, settings):
        processor = ThinkingAwareLogitsProcessor(processor, backend)
    return {"logits_processors": [processor]}


def schema_of(response_format) -> Optional[dict]:
    """The schema a ``response_format`` asks for: ``json_object`` is any object, ``json_schema``
    carries its own, and ``text`` asks for nothing."""
    if isinstance(response_format, str):
        response_format = {"type": response_format}
    kind = (response_format or {}).get("type")
    if kind in (None, "text"):
        return None
    if kind in ("json_object", "object"):
        return {"type": "object"}
    if kind != "json_schema":
        raise ValueError(f"unsupported response_format type {kind!r}")
    schema = (response_format.get("json_schema") or {}).get("schema")
    if schema is None:
        raise ValueError("response_format json_schema needs a schema")
    return schema


def thinks(request: ChatRequest, settings: Settings) -> bool:
    """Whether this run will produce a thinking block -- the request's field, its
    ``chat_template_kwargs``, or the settings. The models flow serves think by default."""
    asked = [(getattr(request, "enable_thinking", None)),
             (kwargs_of(request) or {}).get("enable_thinking"),
             settings.enable_thinking]
    return next((bool(value) for value in asked if value is not None), True)


def gen_kwargs(request: ChatRequest) -> dict:
    """What the request asked for, as generate kwargs -- only the fields it set; what it didn't
    comes from the model's settings, and mlx-vlm's defaults sit under both."""
    out = {field: getattr(request, field) for field in GEN_FIELDS
           if field in request.model_fields_set}
    if "logit_bias" in request.model_fields_set and request.logit_bias:
        out["logit_bias"] = {int(k): v for k, v in request.logit_bias.items()}
    if "stop" in request.model_fields_set and request.stop:   # flow's own: the engine ends on it
        out["stop"] = request.stop
    if "max_completion_tokens" in request.model_fields_set:   # the Responses-API spelling
        out["max_tokens"] = request.max_completion_tokens
    elif "max_tokens" in request.model_fields_set:
        out["max_tokens"] = request.max_tokens
    out.update(kwargs_of(request) or {})     # clients send their thinking settings here
    return out