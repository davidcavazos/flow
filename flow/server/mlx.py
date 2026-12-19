"""The one place flow touches mlx-vlm's server-internal surface.

These names are public in letter (no underscore) but live under ``mlx_vlm.server`` /
``mlx_vlm.tools``, where a reorganization between versions could move them. They are gathered
here so that risk is a one-file fix: nothing outside this module imports those packages, and a
test enforces it. The OpenAI wire models are pydantic schemas flow serves, not owns.

Adapted against mlx-vlm 0.8.3.
"""

from mlx_vlm.server.responses_state import (ToolCallStreamState, finish_content_streams,
                                            make_response_stream_state,
                                            prompt_has_open_thinking, strip_protocol_markers)
from mlx_vlm.server.schemas import (ChatChoice, ChatMessage, ChatRequest, ChatResponse,
                                    ChatStreamChoice, ChatStreamChunk, ModelInfo, ModelsResponse,
                                    OpenAIErrorObject, PromptTokensDetails, UsageStats)
from mlx_vlm.structured import ThinkingAwareLogitsProcessor, build_json_schema_logits_processor
from mlx_vlm.tools.extractor import process_tool_calls
from mlx_vlm.tools.registry import SPECS, load_tool_module
from mlx_vlm.tools.streaming import ToolCallDeltaState

__all__ = ["ToolCallStreamState", "finish_content_streams", "make_response_stream_state",
           "prompt_has_open_thinking", "strip_protocol_markers", "process_tool_calls",
           "ToolCallDeltaState", "SPECS", "load_tool_module",
           "ThinkingAwareLogitsProcessor", "build_json_schema_logits_processor",
           "ChatChoice", "ChatMessage", "ChatRequest", "ChatResponse", "ChatStreamChoice",
           "ChatStreamChunk", "ModelInfo", "ModelsResponse", "OpenAIErrorObject",
           "PromptTokensDetails", "UsageStats"]