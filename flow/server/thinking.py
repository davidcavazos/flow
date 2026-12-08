"""The thinking-block splitter, adapted from mlx-vlm 0.8.3
(``mlx_vlm/server/responses_state.py``: ``_split_thinking`` and the private helpers it reaches
into). Changes from the original: underscore prefixes dropped; the marker table is a module
function instead of a classmethod of ``ThinkingStreamState``, so this does not depend on the
streaming classes (which stay mlx-vlm's, see :mod:`flow.server.mlx`).

A pure text transformation: the model's markup in, ``(reasoning, content)`` out. The streaming
form of the same split lives in :mod:`flow.server.parse`.
"""

import logging
from typing import Any, Optional, Tuple

logger = logging.getLogger("flow.server")

CONTENT_MARKERS = ("<|START_TEXT|>", "<|END_TEXT|>")
REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")
SPLIT_FIELDS = ("content", *REASONING_FIELDS)
REGION_KEYS = ("open", "open_pattern", "close", "close_pattern", "repeats")

# the models' own thinking delimiters, most specific first; a request's markers go in front
DEFAULT_OPEN_CLOSE_MARKERS = (
    ("<|channel>thought", "<channel|>"),
    ("<think>", "</think>"),
    ("<mm:think>", "</mm:think>"),
    ("<|START_THINKING|>", "<|END_THINKING|>"),
)


def build_open_close_markers(thinking_start_token: Optional[str],
                             thinking_end_token: Optional[str]) -> tuple:
    markers = []
    if thinking_start_token and thinking_end_token:
        markers.append((thinking_start_token, thinking_end_token))
    for pair in DEFAULT_OPEN_CLOSE_MARKERS:
        if pair not in markers:
            markers.append(pair)
    return tuple(markers)


def strip_content_markers(text: str) -> str:
    for marker in CONTENT_MARKERS:
        text = text.replace(marker, "")
    return text


def clean_reasoning(reasoning: str, start_marker: str) -> str:
    reasoning = reasoning.replace(start_marker, "")
    if start_marker == "<|channel>thought":
        reasoning = reasoning.removeprefix("thought")
    return reasoning.strip()


def split_thinking(text: str,
                   thinking_start_token: Optional[str] = None,
                   thinking_end_token: Optional[str] = None,
                   starts_in_thinking: bool = False,
                   processor=None,
                   *,
                   prompt: str = "") -> Tuple[Optional[str], str]:
    """``(reasoning, content)`` -- the model's markup split the way the chat surface states it.

    A tokenizer that carries a response template parses first (its own region rules); otherwise the
    marker table does. A generation prompt that already opened a thinking block makes all of the
    text reasoning until a close marker shows up."""
    if not text:
        return None, text

    parsed = parse_response_template(text, processor, prompt=prompt)
    if parsed is not None:
        return parsed

    for start_marker, end_marker in build_open_close_markers(thinking_start_token,
                                                             thinking_end_token):
        start = text.find(start_marker)
        end = text.find(end_marker, start if start >= 0 else 0)
        if start >= 0 and start < end:
            reasoning = text[start + len(start_marker):end].strip()
            content = strip_content_markers(
                text[:start] + text[end + len(end_marker):]).strip()
            return reasoning or None, content

        if end_marker in text:
            reasoning, content = text.split(end_marker, 1)
            return (clean_reasoning(reasoning, start_marker) or None,
                    strip_content_markers(content).strip())

        if start_marker in text:
            return clean_reasoning(text, start_marker) or None, ""

    if starts_in_thinking:
        return strip_content_markers(text).strip() or None, ""

    return None, strip_content_markers(text).strip()


def parse_response_template(text: str, processor, *, prompt: str = ""):
    """``(reasoning, content)`` from the tokenizer's own response-template parser, or None when
    there is no template parser or it does not cover this text."""
    if not text:
        return None
    tokenizer = response_template_tokenizer(processor)
    if tokenizer is not None and hasattr(tokenizer, "parse_response"):
        try:
            parsed = tokenizer.parse_response(
                text,
                reasoning_content_template(tokenizer.response_template),
                prefix=response_template_prefix(tokenizer, prompt),
            )
            # a turn of tool calls alone is a decoded turn with no content
            if isinstance(parsed, dict) and (any(field in parsed for field in SPLIT_FIELDS)
                                             or parsed.get("tool_calls")):
                reasoning = (parsed.get("reasoning_content") or parsed.get("reasoning")
                             or parsed.get("thinking"))
                content = parsed.get("content")
                if reasoning is None or isinstance(reasoning, str):
                    if content is None or isinstance(content, str):
                        return (reasoning.strip() if reasoning else None,
                                content.strip() if content else "")
        except (AttributeError, TypeError, ValueError):
            logger.debug("falling back from the response-template parser", exc_info=True)
    return None


def response_template_tokenizer(processor):
    if processor is None:
        return None
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    return tokenizer if getattr(tokenizer, "response_template", None) is not None else None


def response_template_prefix(tokenizer, prompt: str) -> str:
    if not prompt:
        return ""
    # only a tokenizer that carries a response template reaches here -- flow's own builders do not
    # produce one, so this stays off the critical path and transformers is imported lazily
    from transformers.utils.chat_parsing.response_templates import load_response_template
    template = load_response_template(tokenizer.response_template)
    # without an assistant anchor, the parser would include the whole prompt as output
    return prompt if template.start_anchor_re.search(prompt) else ""


def reasoning_content_template(template: Any) -> Any:
    """The template with its non-split fields trimmed to the region keys, so a malformed tool
    field cannot break reasoning and content parsing."""
    if not isinstance(template, dict):
        return template
    fields = {}
    for name, field in template.get("fields", {}).items():
        if name not in SPLIT_FIELDS:
            field = {key: field[key] for key in REGION_KEYS if key in field}
            field["transform"] = "{content}"    # named capture groups require a transform
        fields[name] = field
    return {**template, "fields": fields}