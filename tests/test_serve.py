"""The server's pure parts: what it parses out of an answer, how it normalizes a request, and what
it decides about memory. The markers are built with chr() so this file stays printable."""

from flow import serve
from mlx_vlm.server.responses_state import (
    ThinkingStreamState, ToolCallStreamState, finish_content_streams,
    make_response_stream_state)
from mlx_vlm.tools.streaming import ToolCallDeltaState

# the markers the model writes: the thinking pair and the call pair
OPEN, CLOSE = chr(60) + "think" + chr(62), chr(60) + "/think" + chr(62)
CALL_OPEN, CALL_CLOSE = chr(60) + "tool_call" + chr(62), chr(60) + "/tool_call" + chr(62)
TEMPLATE = "you write calls as " + CALL_OPEN + "\n<function=NAME>\n...\n"

CALL = "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>"
TOOLS = [{"type": "function",
          "function": {"name": "read_file",
                       "parameters": {"type": "object",
                                      "properties": {"path": {"type": "string"}}}}}]


class Tok:
    """Enough of a tokenizer for the library's registry and splitter to work with."""
    tokenizer = None
    response_template = None

    def __init__(self, template=TEMPLATE):
        self.chat_template = template


def test_the_answer_is_split_into_its_parts():
    text = ("The user wants the file read.\n"
            + OPEN + "\nwhat to do next\n" + CLOSE + "\n\n"
            + CALL_OPEN + "\n" + CALL + "\n" + CALL_CLOSE + "\n")
    thinking, content, calls = serve.parse(text, Tok(), TOOLS, "", {})
    assert thinking == "what to do next"
    assert content == "The user wants the file read."
    assert calls[0]["function"] == {"name": "read_file", "arguments": '{"path": "README.md"}'}
    assert calls[0]["type"] == "function" and len(calls[0]["id"]) == 36


def test_a_generation_prompt_that_opened_the_block_keeps_the_reasoning_split():
    text = "thinking about it\n" + CLOSE + "\nthe answer"
    thinking, content, calls = serve.parse(text, Tok(), TOOLS, "the prompt " + OPEN, {})
    assert thinking == "thinking about it"
    assert content == "the answer"
    assert calls == []


def test_an_answer_without_a_call_is_not_a_call():
    assert serve.parse("just an answer", Tok(), TOOLS, "", {}) == (None, "just an answer", [])


def test_pi_instructions_become_the_leading_system_message():
    messages = [{"role": "developer", "content": "x"}, {"role": "user", "content": "y"},
                {"role": "assistant", "content": "z"}]
    assert [m["role"] for m in serve.normalize(messages)] == ["system", "user", "assistant"]


def test_the_template_gets_the_fields_it_wants():
    messages = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": None,
                 "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "bash",
                                              "arguments": '{"command": "ls"}'}}]},
                {"role": "assistant", "content": "two files"}]
    out = serve.normalize(messages)
    assert out[2]["tool_calls"] == []            # an assistant turn with no call still gets the field
    call = out[1]["tool_calls"][0]
    assert call["id"] == "c1" and call["function"]["arguments"] == {"command": "ls"}


def test_a_streamed_answer_carries_structure_not_markup():
    # the same three states the stream route feeds token by token
    text = ("The user wants the file read.\n" + OPEN + "\nwhat to do next\n" + CLOSE + "\n\n"
            + CALL_OPEN + "\n" + CALL + "\n" + CALL_CLOSE + "\n")
    answer = serve.parse(text, Tok(), TOOLS, "", {})
    thinking, visible = (make_response_stream_state(Tok(), False, None, None),
                         ThinkingStreamState(False, None, None))
    module = serve.parser_for(Tok())
    calls = ToolCallDeltaState(module, TOOLS)
    kept = ToolCallStreamState(module.tool_call_start, module.tool_call_end)

    reasoning, content, tool_calls = [], [], []
    for token in text.split(" "):
        delta = thinking.feed(token + " ", last=False)
        tool_calls += calls.feed(visible.feed(token + " ", last=False).content)
        reasoning.append(delta.reasoning)
        content.append(kept.feed(delta.content, last=False))
    tail_reasoning, tail = finish_content_streams(thinking, kept)
    reasoning.append(tail_reasoning)
    content.append(tail)
    tool_calls += calls.finish(answer[2])

    flat = lambda parts: " ".join(" ".join(p for p in parts if p).split())
    assert flat(reasoning) == "what to do next"
    assert flat(content) == "The user wants the file read."
    assert [c["function"]["name"] for c in tool_calls] == ["read_file"]
    assert "".join(c["function"]["arguments"] for c in tool_calls) == '{"path": "README.md"}'


def test_usage_is_the_openai_shape():
    metrics = {"prompt_tokens": 3, "tokens": 2}
    assert serve.usage(metrics) == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
