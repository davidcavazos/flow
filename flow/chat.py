"""Chat messages to a prompt: the normalization every template expects, and the render.

Pure, and shared: ``flow run`` and the OpenAI endpoint render the same conversation the same way.
Adapted from mlx-vlm 0.8.3 (``server/request_normalization.py``), with the underscore prefixes
dropped and the instruction fold made pure (it returns the conversation, not a mutation).
"""

import json
from typing import List, Optional

from mlx_vlm.prompt_utils import extract_text_from_content, normalize_image_content

from .settings import Settings

class Message(dict):
    """A message that answers any key a template reads by index. Some templates read
    ``message['tool_calls']`` and ``message['tool_responses']`` on every message, and a key the
    conversation never carried is an empty list to them."""

    def __missing__(self, key):
        return []


def chat_message_to_prompt(message: dict) -> Message:
    """One API message as the chat template expects it: list content folded to text, tool-call
    arguments back to dicts (templates iterate them with ``|items``), and the metadata fields the
    templates read kept."""
    content = message.get("content")
    if isinstance(content, list):
        content = (normalize_image_content(content) if message["role"] == "user"
                   else extract_text_from_content(content))
    msg = Message(role=message["role"], content=content)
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
    message, and tool-call arguments back to dicts."""
    out = [chat_message_to_prompt(m if isinstance(m, dict) else m.model_dump()) for m in messages]
    return normalize_instruction_messages(out)


def template_kwargs(settings) -> dict:
    """The thinking settings to hand the template -- only the ones someone set."""
    return {key: value for key in Settings.TEMPLATE
            if (value := getattr(settings, key, None)) is not None}



def render(tokenizer, messages: list, tools=None, settings: Optional[Settings] = None,
           extra: Optional[dict] = None) -> str:
    """The prompt for these messages. A model with no chat template gets its last message."""
    normalized = normalize(messages)
    if not tokenizer.chat_template:
        return str(normalized[-1].get("content") or "") if normalized else ""
    return tokenizer.apply_chat_template(normalized, tools=tools, add_generation_prompt=True,
                                         tokenize=False,
                                         **{**template_kwargs(settings), **(extra or {})})
