"""The request side, as pure transformations: messages and knobs in, prompt and generate kwargs out.

Nothing here touches a model, a device or the network -- it is the shape of the data the engine
and the template want, decided before any of that happens. The message normalization is adapted
from mlx-vlm 0.8.3 (``server/request_normalization.py``), with the underscore prefixes dropped and
the instruction fold made pure (it returns the conversation instead of mutating the caller's).
"""

import json
from typing import List, Optional

from mlx_vlm.prompt_utils import extract_text_from_content, normalize_image_content
from transformers import PreTrainedTokenizerFast

from flow.settings import Settings

from . import tools
from .mlx import (ChatRequest, ThinkingAwareLogitsProcessor,
                  build_json_schema_logits_processor)

# the OpenAI request fields that map straight onto mlx-vlm's generate kwargs
GEN_FIELDS = ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
              "repetition_context_size", "presence_penalty", "presence_context_size",
              "frequency_penalty", "frequency_context_size", "enable_thinking",
              "thinking_budget", "thinking_start_token", "thinking_end_token")


def chat_message_to_prompt(message: dict) -> dict:
    """One API message as the chat template expects it: list content folded to text, tool-call
    arguments back to dicts (templates iterate them with ``|items``), and the metadata fields the
    templates read kept."""
    content = message.get("content")
    if isinstance(content, list):
        content = (normalize_image_content(content) if message["role"] == "user"
                   else extract_text_from_content(content))
    msg = {"role": message["role"], "content": content}
    if message.get("tool_calls") is not None:
        msg["tool_calls"] = [_call_as_dict(tc) for tc in message["tool_calls"]]
    for field in ("tool_call_id", "name", "reasoning_content"):
        if message.get(field) is not None:
            msg[field] = message[field]
    if message.get("reasoning_content") is not None:
        msg["reasoning"] = message["reasoning_content"]
    return msg


def _call_as_dict(tc) -> dict:
    """A tool call with its arguments as a dict -- a JSON string in the arguments becomes ``{}``
    when it does not parse, the way the template would have failed on it anyway."""
    tc = dict(tc) if isinstance(tc, dict) else tc
    if isinstance(tc, dict) and "function" in tc:
        fn = dict(tc["function"])
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                fn["arguments"] = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                fn["arguments"] = {}
        tc["function"] = fn
    return tc


def normalize_instruction_messages(chat_messages: List[dict],
                                   instructions: Optional[str] = None) -> List[dict]:
    """The conversation with every system/developer turn folded into one leading system message --
    some clients send the system prompt as a ``developer`` turn, and templates read only ``system``.
    Pure: it returns the conversation, it does not mutate the caller's."""
    parts = [instructions] if instructions else []
    conversation = []
    for message in chat_messages:
        if message.get("role") in ("system", "developer"):
            if message.get("content"):
                parts.append(str(message["content"]))
        else:
            conversation.append(message)
    if parts and "\n\n".join(parts):
        conversation.insert(0, {"role": "system", "content": "\n\n".join(parts)})
    return conversation


def normalize(messages: list) -> list:
    """The messages as the chat template expects them: instructions folded into the leading system
    message, tool-call arguments back to dicts, and a ``tool_calls`` field on every assistant
    message -- the template reads it even on the ones that made no call."""
    out = [chat_message_to_prompt(m if isinstance(m, dict) else m.model_dump()) for m in messages]
    for m in out:
        if m["role"] == "assistant" and not m.get("tool_calls"):
            m["tool_calls"] = []
    return normalize_instruction_messages(out)


def template_kwargs(settings: Settings) -> dict:
    """The thinking settings to hand the template -- only the ones someone set."""
    return {key: value for key in Settings.TEMPLATE
            if (value := getattr(settings, key, None)) is not None}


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


def prompt_of(tokenizer, messages: list, tools, settings: Settings, extra: Optional[dict] = None) -> str:
    """The rendered prompt: the request's own template settings (``extra``) win over the ones the
    settings file, the command line or the model's default supply. A model with no chat template
    gets its last message -- the same fallback :meth:`flow.engine.Model.chat` makes."""
    normalized = normalize(messages)
    if not tokenizer.chat_template:
        return str(normalized[-1].get("content") or "") if normalized else ""
    return tokenizer.apply_chat_template(normalized, tools=tools,
                                         add_generation_prompt=True, tokenize=False,
                                         **{**template_kwargs(settings), **(extra or {})})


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