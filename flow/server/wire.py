"""The OpenAI wire format, as pure construction: data in, schema objects out.

Nothing here reaches a model or the network -- it is the shape of the response, the stream event,
the error. The schemas are mlx-vlm's pydantic models (reached through :mod:`flow.server.mlx`);
flow serves them, it does not own them.
"""

import json

from fastapi.responses import JSONResponse

from .mlx import (ChatMessage, ChatStreamChoice, ChatStreamChunk, OpenAIErrorObject,
                  PromptTokensDetails, UsageStats)

DONE = "data: [DONE]\n\n"


def delta(*, content=None, reasoning=None, tool_calls=None) -> ChatMessage:
    """An assistant message carrying whatever changed in this step -- the stream's unit."""
    return ChatMessage(role="assistant", content=content, reasoning_content=reasoning,
                       tool_calls=tool_calls)


def chunk(request_id: str, created: int, model: str, message: ChatMessage,
          finish: str = None, index: int = 0) -> ChatStreamChunk:
    """One SSE chunk: a delta for one of the request's choices, and optionally the finish reason
    that closes it."""
    return ChatStreamChunk(id=request_id, created=created, model=model,
                           choices=[ChatStreamChoice(index=index, delta=message,
                                                     finish_reason=finish)])


def usage_chunk(request_id: str, created: int, model: str, usage: UsageStats) -> ChatStreamChunk:
    """The trailing usage event, when the client asked for usage in the stream options."""
    return ChatStreamChunk(id=request_id, created=created, model=model, usage=usage)


def usage_of(ran: list) -> UsageStats:
    """What the request cost across every choice it asked for, in the OpenAI shape -- including
    what the prefix cache served."""
    prompt = sum(metrics.prompt_tokens for metrics in ran)
    tokens = sum(metrics.tokens for metrics in ran)
    return UsageStats(prompt_tokens=prompt, completion_tokens=tokens,
                      total_tokens=prompt + tokens,
                      prompt_tokens_details=PromptTokensDetails(
                          cached_tokens=sum(metrics.cached_tokens for metrics in ran)))


def error_object(message: str) -> dict:
    return OpenAIErrorObject(message=message, code="server_error",
                             type="server_error").model_dump()


def sse(event: ChatStreamChunk) -> str:
    return f"data: {event.model_dump_json()}\n\n"


def error_event(message: str) -> str:
    """A stream error event -- a generation that failed mid-stream has no response left to carry it."""
    return f"data: {json.dumps({'error': error_object(message)})}\n\n"


def error(status: int, message: str) -> JSONResponse:
    kind = "server_error" if status >= 500 else "invalid_request_error"
    return JSONResponse({"error": OpenAIErrorObject(message=message, code=kind,
                                                    type=kind).model_dump()}, status_code=status)