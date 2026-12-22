"""The server's pure parts: what it parses out of an answer, how it normalizes a request, and what
it decides about memory. The markers are built with chr() so this file stays printable."""

from types import SimpleNamespace

from flow.engine import Metrics
from flow.runtime import checkpoints
from flow.chat import normalize
from flow.server import chat, parse, tools, wire
from mlx_vlm.server.responses_state import (
    ThinkingStreamState, ToolCallStreamState, finish_content_streams,
    make_response_stream_state)
from mlx_vlm.tools.streaming import ToolCallDeltaState


def spec_model(checkpoints: bool = True):
    """A loaded model's spec, as far as the prefix cache reads it."""
    return SimpleNamespace(spec=SimpleNamespace(arch="qwen35", path="x", checkpoints=checkpoints,
                                                checkpoint_close=""), model=None)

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

    def encode(self, text, **kw):
        return text.split()

    def get_vocab(self):
        return {}

    def apply_chat_template(self, messages, **kw):
        return " ".join(m["content"] for m in messages)


def test_the_answer_is_split_into_its_parts():
    text = ("The user wants the file read.\n"
            + OPEN + "\nwhat to do next\n" + CLOSE + "\n\n"
            + CALL_OPEN + "\n" + CALL + "\n" + CALL_CLOSE + "\n")
    thinking, content, calls = parse.parse(text, Tok(), TOOLS, "", {})
    assert thinking == "what to do next"
    assert content == "The user wants the file read."
    assert calls[0]["function"] == {"name": "read_file", "arguments": '{"path": "README.md"}'}
    assert calls[0]["type"] == "function" and len(calls[0]["id"]) == 36


def test_a_generation_prompt_that_opened_the_block_keeps_the_reasoning_split():
    text = "thinking about it\n" + CLOSE + "\nthe answer"
    thinking, content, calls = parse.parse(text, Tok(), TOOLS, "the prompt " + OPEN, {})
    assert thinking == "thinking about it"
    assert content == "the answer"
    assert calls == []


def test_an_answer_without_a_call_is_not_a_call():
    assert parse.parse("just an answer", Tok(), TOOLS, "", {}) == (None, "just an answer", [])


def test_pi_instructions_become_the_leading_system_message():
    messages = [{"role": "developer", "content": "x"}, {"role": "user", "content": "y"},
                {"role": "assistant", "content": "z"}]
    assert [m["role"] for m in normalize(messages)] == ["system", "user", "assistant"]


def test_the_template_gets_the_fields_it_wants():
    messages = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": None,
                 "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "bash",
                                              "arguments": '{"command": "ls"}'}}]},
                {"role": "assistant", "content": "two files"}]
    out = normalize(messages)
    assert out[2]["tool_calls"] == []            # an assistant turn with no call still gets the field
    call = out[1]["tool_calls"][0]
    assert call["id"] == "c1" and call["function"]["arguments"] == {"command": "ls"}


def test_a_streamed_answer_carries_structure_not_markup():
    # the same three states the stream route feeds token by token
    text = ("The user wants the file read.\n" + OPEN + "\nwhat to do next\n" + CLOSE + "\n\n"
            + CALL_OPEN + "\n" + CALL + "\n" + CALL_CLOSE + "\n")
    answer = parse.parse(text, Tok(), TOOLS, "", {})
    thinking, visible = (make_response_stream_state(Tok(), False, None, None),
                         ThinkingStreamState(False, None, None))
    module = tools.parser_for(Tok())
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


def test_the_stream_parser_wires_the_same_structure():
    # the same answer through StreamParser: the deltas it emits and the finish it returns are what
    # the stream route sends -- reasoning and content split, the call reached the client, and the
    # finish carries the full parse (the streamed call is not repeated in the remainder)
    text = ("The user wants the file read.\n" + OPEN + "\nwhat to do next\n" + CLOSE + "\n\n"
            + CALL_OPEN + "\n" + CALL + "\n" + CALL_CLOSE + "\n")
    parser = parse.StreamParser(Tok(), TOOLS, "", {})
    contents, reasonings, streamed = [], [], []
    for token in text.split(" "):
        message = parser.feed(token + " ", last=False)
        if message is None:
            continue
        contents.append(message.content)
        reasonings.append(message.reasoning_content)
        streamed += message.tool_calls or []
    finish = parser.finish(text)

    flat = lambda parts: " ".join(" ".join(p for p in parts if p).split())
    assert flat(reasonings) == "what to do next"
    assert flat(contents) == "The user wants the file read."
    assert [c["function"]["name"] for c in finish.all_calls] == ["read_file"]
    assert "".join(c["function"]["arguments"] for c in finish.all_calls) == '{"path": "README.md"}'
    assert "read_file" in [c["function"]["name"] for c in streamed]   # it reached the client
    assert finish.reason == "tool_calls" and finish.warning == ""


def _feed(text: str, chunks: list):
    """Run StreamParser over a chunking of ``text``; the last chunk carries ``last=True``, as the
    engine marks the final token. Returns ``(contents, reasonings, streamed_args, finish)``."""
    parser = parse.StreamParser(Tok(), TOOLS, "", {})
    contents, reasonings, streamed = [], [], []
    for i, chunk in enumerate(chunks):
        message = parser.feed(chunk, last=(i == len(chunks) - 1))
        if message is None:
            continue
        contents.append(message.content or "")
        reasonings.append(message.reasoning_content or "")
        streamed += message.tool_calls or []
    args = "".join(c["function"].get("arguments", "") for c in streamed)
    return "".join(contents), "".join(reasonings), args, parser.finish(text)


_CHUNKINGS = {
    "char": lambda t: list(t),                       # worst case: every token alone
    "tri": lambda t: [t[i:i + 3] for i in range(0, len(t), 3)],   # small fixed pieces
    "whole": lambda t: [t],
}


def test_a_fragmented_answer_streams_structure_not_markup():
    # however the tokens are cut, the call streams, the reasoning and content split, and no markup
    # leaks: a split marker held at a chunk boundary must not reach the client as answer text
    text = ("The user wants the file read.\n" + OPEN + "\nwhat to do next\n" + CLOSE + "\n\n"
            + CALL_OPEN + "\n" + CALL + "\n" + CALL_CLOSE + "\n")
    for name, chunk in _CHUNKINGS.items():
        contents, reasonings, args, finish = _feed(text, chunk(text))
        assert contents.strip() == "The user wants the file read.", name
        assert reasonings.strip() == "what to do next", name
        assert args == '{"path": "README.md"}', name
        assert [c["function"]["name"] for c in finish.all_calls] == ["read_file"], name
        assert finish.reason == "tool_calls" and finish.warning == "", name


def test_a_bare_call_is_wrapped_and_streamed():
    # a call with no wrapper markers: the rewriter inserts them, and the call still streams whole
    text = "The user wants the file read.\n" + CALL + "\n"
    for name, chunk in _CHUNKINGS.items():
        contents, reasonings, args, finish = _feed(text, chunk(text))
        assert contents.strip() == "The user wants the file read.", name
        assert args == '{"path": "README.md"}', name
        assert finish.warning == "", name


def test_a_repeated_parameter_does_not_break_the_stream():
    # a model that writes the same parameter twice: the incremental parse diverges, but the stream
    # carries on and the finish parse delivers one call
    text = (CALL_OPEN + "\n<function=read_file>\n<parameter=path>\nA\n</parameter>"
            + "\n<parameter=path>\nB\n</parameter>\n</function>\n" + CALL_CLOSE)
    for name, chunk in _CHUNKINGS.items():
        contents, reasonings, args, finish = _feed(text, chunk(text))   # must not raise
        assert [c["function"]["name"] for c in finish.all_calls] == ["read_file"], name
        assert contents.strip() == "", name


def _chunks(text: str, size: int):
    """Split ``text`` into chunks of ``size`` characters -- a tokenizer's token boundary."""
    return [text[i:i + size] for i in range(0, len(text), size)]


# the call shapes the qwen family writes, beyond the parser's canonical param-block form: inline
# JSON arguments (named or not), a bare name tag, a name on its own line, a nested call marker,
# and the invoke spelling of a call and of a parameter
SHAPES = {
    "param-block": "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>",
    "inline-named": '<function=read_file> {"path": "README.md"} </function>',
    "inline-anon": '<function>\n{"path": "README.md"}\n</function>',
    "bare-tag": 'read_file>\n{"path": "README.md"}\n</read_file>',
    "name-line": 'read_file\n{"path": "README.md"}\n</read_file>',
    "nested-marker": 'read_file\n\n' + CALL_OPEN + '\n{"path": "README.md"}\n</read_file>',
    "invoke": '<invoke name="read_file">\n<parameter name="path">README.md</parameter>\n</invoke>',
    "invoke-newline": '<invoke name="read_file">\n<parameter name="path">\nREADME.md\n</parameter>\n</invoke>',
    "param-name": '<function=read_file>\n<parameter name="path">README.md</parameter>\n</function>',
    "lone-value": '<function=read_file>\nREADME.md\n</function>',
    "lone-value-fc": '<function_calls=read_file>\nREADME.md\n</function>',
    "unclosed-parameter": '<function=read_file>\n<parameter name="path">README.md',
}
CHUNK_SIZES = (1, 4, 8, 16)


def _wrapped(body: str) -> str:
    """A full answer: content, then the call shape between the call markers."""
    return "The user wants the file read.\n" + CALL_OPEN + "\n" + body + "\n" + CALL_CLOSE


def test_every_call_shape_streams_at_every_chunk_size():
    # however the tokens are cut -- one character at a time, or in wide chunks -- each call shape
    # streams its call whole, with the arguments intact and no warning
    for shape, body in SHAPES.items():
        text = _wrapped(body)
        for size in CHUNK_SIZES:
            contents, reasonings, args, finish = _feed(text, _chunks(text, size))
            assert [c["function"]["name"] for c in finish.all_calls] == ["read_file"], (shape, size)
            assert "".join(c["function"]["arguments"] for c in finish.all_calls) == '{"path": "README.md"}', (shape, size)
            assert finish.warning == "", (shape, size)
            assert contents.strip() == "The user wants the file read.", (shape, size)


def test_a_call_with_a_tail_and_a_sibling_streams_both():
    # a call followed by more answer text, and a second call: neither the markup nor the text
    # between the calls leaks, and both calls arrive
    body = SHAPES["param-block"]
    text = ("The user wants the file read.\n" + CALL_OPEN + "\n" + body + "\n" + CALL_CLOSE
            + "\n" + CALL_OPEN + "\n" + body + "\n" + CALL_CLOSE + "\nDone.")
    for size in CHUNK_SIZES:
        contents, reasonings, args, finish = _feed(text, _chunks(text, size))
        assert len(finish.all_calls) == 2, size
        assert finish.warning == "", size
        assert contents.strip() == "The user wants the file read.\n\n\nDone.", size


def test_a_close_left_outside_a_call_is_not_answer():
    # a nameless call, and a close the model left after the markers: neither reaches the answer
    text = ("What is this?\n" + CALL_OPEN + "\n" + SHAPES["param-block"] + "\n"
            + CALL_OPEN + "\n<function>read_file</function>\n" + CALL_CLOSE + "\n</function>")
    for size in CHUNK_SIZES:
        contents, reasonings, args, finish = _feed(text, _chunks(text, size))
        assert contents.strip() == "What is this?", size
        assert finish.all_calls, size
    reasoning, content, calls = parse.parse(text, Tok(), TOOLS, "", {})
    assert content == "What is this?", content


def test_a_call_named_between_its_tags_is_delivered():
    # <function>NAME</function>: the name is the text between the tags. The call ends at the close,
    # so a value the model wrote after it stays as answer text
    text = "The user wants the file read.\n" + CALL_OPEN + "\n<function>read_file</function>\n"
    for size in CHUNK_SIZES:
        contents, reasonings, args, finish = _feed(text, _chunks(text, size))
        assert [c["function"]["name"] for c in finish.all_calls] == ["read_file"], size
        assert finish.warning == "", size
        assert contents.strip() == "The user wants the file read.", size


def test_a_bare_invoke_call_is_wrapped_and_streamed():
    # the invoke spelling with no call markers at all: the rewriter wraps it, and the call streams
    text = "The user wants the file read.\n" + SHAPES["invoke"] + "\n"
    for name, chunk in _CHUNKINGS.items():
        contents, reasonings, args, finish = _feed(text, chunk(text))
        assert contents.strip() == "The user wants the file read.", name
        assert args == '{"path": "README.md"}', name
        assert finish.warning == "", name


def test_an_unterminated_invoke_call_is_surfaced():
    # an invoke call that never closes: the held text surfaces with a warning, not silently dropped
    text = "The user wants the file read.\n" + CALL_OPEN + "\n" + SHAPES["invoke"].replace("</invoke>", "")
    contents, reasonings, args, finish = _feed(text, _chunks(text, 1))
    assert finish.warning.startswith("held call"), finish.warning
    assert finish.tail is not None and finish.tail.content, "the held text must surface"


def test_a_function_calls_wrapper_is_protocol_not_answer():
    # a model that wraps the call in a function_calls block, with or without the call markers:
    # the wrapper is protocol, and the call still streams
    body = "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>"
    wrapped = "<function_calls>\n" + body + "\n</function_calls>"
    for text in (_wrapped(wrapped), _wrapped(CALL_OPEN + "\n" + wrapped + "\n" + CALL_CLOSE),
                 "The user wants the file read.\n" + wrapped):
        for size in CHUNK_SIZES:
            contents, reasonings, args, finish = _feed(text, _chunks(text, size))
            assert [c["function"]["name"] for c in finish.all_calls] == ["read_file"], size
            assert finish.warning == "", size
            assert contents.strip() == "The user wants the file read.", text[:20]


def test_every_call_shape_parses_whole():
    # the same shapes through the whole-answer parse: the call is delivered, no markup leaks
    for shape, body in SHAPES.items():
        reasoning, content, calls = parse.parse(_wrapped(body), Tok(), TOOLS, "", {})
        assert [c["function"]["name"] for c in calls] == ["read_file"], shape
        assert "".join(c["function"]["arguments"] for c in calls) == '{"path": "README.md"}', shape
        assert content == "The user wants the file read.", shape


def test_a_run_cut_mid_call_never_leaks_the_markup():
    # a stream that stops at the opener, mid-body, mid-parameter, or on a half-written close:
    # what the model wrote before the call is the answer, and the unfinished markup is not
    lead = "The user wants the file read.\n" + CALL_OPEN + "\n" + SHAPES["param-block"]
    for cut, text in (("opener", lead[:len(lead) - len(SHAPES["param-block"])]),
                      ("body", lead[:40]),
                      ("parameter", lead[:lead.index("</parameter>")]),
                      ("half-close", lead + "\n" + CALL_CLOSE[:6])):
        for size in CHUNK_SIZES:
            contents, reasonings, args, finish = _feed(text, _chunks(text, size))
            assert contents.strip() == "The user wants the file read.", (cut, size, contents)
            assert chr(60) not in contents, (cut, size, contents)


def test_prose_that_looks_like_a_marker_is_the_answer():
    # a tag the parser would like to read is prose when there is no call to read
    text = "In C++ you write <function> and <template>."
    contents, reasonings, args, finish = _feed(text, _chunks(text, 1))
    assert contents == text
    assert finish.all_calls == [] and finish.warning == ""
    assert parse.parse(text, Tok(), TOOLS, "", {})[1] == text


def test_a_call_with_no_arguments_is_still_a_call():
    text = "answer\n" + CALL_OPEN + "\n<function=read_file>\n</function>\n" + CALL_CLOSE
    contents, reasonings, args, finish = _feed(text, _chunks(text, 1))
    assert [c["function"]["name"] for c in finish.all_calls] == ["read_file"]
    assert contents.strip() == "answer"
    assert parse.parse(text, Tok(), TOOLS, "", {})[2][0]["function"]["name"] == "read_file"


def test_a_call_written_inside_the_thinking_block_is_delivered():
    text = ("answer\n" + OPEN + "\nthinking\n" + SHAPES["param-block"] + "\n" + CLOSE + "\n")
    contents, reasonings, args, finish = _feed(text, _chunks(text, 1))
    assert [c["function"]["name"] for c in finish.all_calls] == ["read_file"]
    assert reasonings.strip() == "thinking"
    assert contents.strip() == "answer"


def test_a_value_that_looks_like_a_tag_does_not_cut_the_call():
    text = ("answer\n" + CALL_OPEN + "\n<function=read_file>\n<parameter=path>\na<function=b\n"
            + "</parameter>\n</function>\n" + CALL_CLOSE)
    contents, reasonings, args, finish = _feed(text, _chunks(text, 1))
    assert finish.all_calls[0]["function"]["arguments"] == '{"path": "a<function=b"}', args
    assert contents.strip() == "answer"


def test_two_calls_with_nothing_between_them():
    call = CALL_OPEN + "\n" + SHAPES["param-block"] + "\n" + CALL_CLOSE
    text = call + call
    contents, reasonings, args, finish = _feed(text, _chunks(text, 1))
    assert [c["function"]["name"] for c in finish.all_calls] == ["read_file", "read_file"]
    assert contents.strip() == ""
    assert parse.parse(text, Tok(), TOOLS, "", {})[1] is None


def test_a_call_with_no_tools_declared_still_parses():
    # the request carries no tools: the rewriter has nothing to match, and the markup is not answer
    text = "answer\n" + CALL_OPEN + "\n" + SHAPES["param-block"] + "\n" + CALL_CLOSE
    parser = parse.StreamParser(Tok(), [], "", {})
    contents = []
    for i, chunk in enumerate(_chunks(text, 1)):
        message = parser.feed(chunk, last=(i == len(text)))
        if message is not None:
            contents.append(message.content or "")
    assert "".join(contents).strip() == "answer"


def test_an_answer_that_is_only_a_call_has_no_content():
    text = CALL_OPEN + "\n" + SHAPES["param-block"] + "\n" + CALL_CLOSE
    contents, reasonings, args, finish = _feed(text, _chunks(text, 1))
    assert contents.strip() == ""
    assert [c["function"]["name"] for c in finish.all_calls] == ["read_file"]


def test_a_held_call_is_surfaced_not_dropped():
    # a call the run cut short -- the opener written, the close never arrives -- is surfaced as
    # content with a warning, never dropped silently
    text = "The user wants the file read.\n" + CALL_OPEN + "\n<function=read_file>\n"
    contents, reasonings, args, finish = _feed(text, _chunks(text, 1))
    assert finish.warning.startswith("held call"), finish.warning
    assert finish.tail is not None and finish.tail.content, "the held text must surface"


def test_raw_response_returns_the_model_text_unparsed():
    # raw_response: the model's markup is the answer -- no thinking split, no call parsing
    text = _wrapped(SHAPES["param-block"])
    reasoning, content, calls = parse.parse(text, Tok(), TOOLS, "", {"raw_response": True})
    assert reasoning is None
    assert calls == []
    assert content == text.strip()


def _stream(model, request):
    """One streaming request against a stub manager, as a list of SSE events."""
    import asyncio

    from flow.server import app as appmod

    manager = SimpleNamespace(
        loaded={"m": model},
        entries={"m": SimpleNamespace(settings=SimpleNamespace(to_dict=lambda: {}, seed=0))},
        checkpoints={"m": None})
    app = appmod.App.__new__(appmod.App)
    app.m = manager

    async def collect():
        return [event async for event in app.stream("r", "m", model,
                                                    manager.entries["m"].settings, request)]

    return asyncio.run(asyncio.wait_for(collect(), 10))


def test_a_stream_that_succeeds_closes_with_its_answer():
    from flow.server import app as appmod
    from mlx_vlm.server.schemas import ChatRequest

    class Ok:
        spec = SimpleNamespace(path="x")
        args = {"max_kv_size": 100, "prefill_step_size": 64}
        tokenizer = Tok()
        apc = None

        def generate(self, prompt, on_token=None, **kw):
            on_token("hello", True)
            from flow.engine import Metrics
            return "hello", Metrics(tokens=1)

    events = _stream(Ok(), ChatRequest(model="m", stream=True,
                                       messages=[{"role": "user", "content": "hi"}]))
    assert "hello" in "".join(events)
    assert events[-1].startswith("data: [DONE]")


def test_a_generation_that_raises_ends_the_stream_with_an_error():
    # the reader waits on the queue's sentinel; a run that raises before its first token has to
    # put it there anyway, or the stream never ends
    from flow.server import app as appmod
    from mlx_vlm.server.schemas import ChatRequest

    class Boom:
        spec = SimpleNamespace(path="x")
        args = {"max_kv_size": 100, "prefill_step_size": 64}
        tokenizer = Tok()
        apc = None

        def generate(self, prompt, **kw):
            raise RuntimeError("boom")

    events = _stream(Boom(), ChatRequest(model="m", stream=True,
                                         messages=[{"role": "user", "content": "hi"}]))
    assert "generation failed: boom" in events[-1]


def test_usage_is_the_openai_shape():
    metrics = Metrics(prompt_tokens=300, tokens=2, cached_tokens=256)
    assert wire.usage_of([metrics]).model_dump() == {
        "prompt_tokens": 300, "completion_tokens": 2, "total_tokens": 302,
        "prompt_tokens_details": {"cached_tokens": 256}}


CLOSE_MARK = chr(60) + "|im_end|" + chr(62)


class Counting:
    """A tokenizer that charges one id per word, one for the marker and one for the newline after
    it -- what the real one does -- so a boundary is a count."""

    def encode(self, text, add_special_tokens=True):
        return text.replace(CLOSE_MARK, " M ").replace("\n", " N ").split()

    def get_vocab(self):
        return {CLOSE_MARK: "M"}

    eos_token_id = "M"


SETTINGS = {"checkpoints": 5, "prefill_batch_size": 512}


def test_a_plan_over_the_server_limit_is_refused_before_anything_is_evicted():
    # evicting cannot make a model that is over the limit fit, so it is refused where it stands
    from flow.server.manager import Manager

    class M(Manager):
        evicted = []

        def evict(self, name):
            M.evicted.append(name)

        def spec_of(self, entry):
            from flow.plan import ModelPlan
            return SimpleNamespace(plan=lambda _s: ModelPlan(
                spec=None, settings=None, fits=False, cost={}, reason="does not fit"))

    m = M({"big": SimpleNamespace(name="big", path="x",
                                  settings=SimpleNamespace(memory_limit_headroom_mb=0))},
          10 * 10**9)
    m.loaded["small"] = SimpleNamespace(_lru=0.0)
    try:
        m.acquire("big")
        assert False, "should have been refused"
    except ValueError as e:
        assert "does not fit" in str(e)
    assert M.evicted == [] and "small" in m.loaded


def test_a_close_marker_the_vocabulary_lacks_finds_no_boundary():
    # an architecture whose template ends a turn differently has to say so, or the conversation
    # silently runs without checkpoints
    messages = [{"role": "user", "content": "a b"}, {"role": "user", "content": "c"}]
    rendered = "".join(f"{m['role']}\n{m['content']}{CLOSE_MARK}\n" for m in messages)
    assert checkpoints.boundaries(Counting(), rendered, SETTINGS, CLOSE_MARK) == [6]
    assert checkpoints.boundaries(Counting(), rendered, SETTINGS, "no-such-marker") == []


def rendered(messages) -> str:
    return "".join(f"{m['role']}\n{m['content']}{CLOSE_MARK}\n" for m in messages)


def test_every_message_but_the_newest_gets_a_checkpoint():
    messages = [{"role": "user", "content": "a b c"}, {"role": "assistant", "content": "d e"},
                {"role": "user", "content": "f g"}]
    # 7 = role, newline, three words, marker, newline; +6 = role, newline, two words, marker,
    # newline. The newest turn is the one left out.
    assert checkpoints.boundaries(Counting(), rendered(messages), SETTINGS) == [7, 13]


def test_the_instruction_block_gets_its_own_checkpoint():
    # every conversation starts with it, so this checkpoint is shared across conversations
    messages = [{"role": "system", "content": "a b c"}, {"role": "user", "content": "d e"},
                {"role": "assistant", "content": "f"}, {"role": "user", "content": "g h"}]
    assert checkpoints.boundaries(Counting(), rendered(messages), SETTINGS) == [7, 13, 18]


def test_the_disk_tier_keeps_only_what_flow_asked_for():
    class Disk:
        def __init__(self):
            self.saved = []
            self._exact_index = {}

        def save_exact_cache(self, cache_hash, token_ids, extra_hash, prompt_cache, **kw):
            self.saved.append(len(token_ids))
            return True

    class Manager:
        disk = None
        flow_name = "test"

        def store_exact_cache(self, token_ids, prompt_cache, **kw):
            # the real manager hands every store to the tier, which is where the filter sits
            self.disk.save_exact_cache(1, token_ids, 0, [])
            return True

    disk, manager = Disk(), Manager()
    kept = checkpoints.DiskFilter(disk, manager)
    manager.disk = kept
    run = checkpoints.Run(manager)
    run.flow_disk = {2}
    run.store_exact_cache([1, 2], [])                # the request stamps the filter, then stores
    run.store_exact_cache([1], [])                   # not in this request's set: memory only
    assert disk.saved == [2]


def test_only_the_shared_checkpoint_goes_to_disk_without_a_cap():
    settings = {"checkpoints": 5, "checkpoints_disk_gb": 0, "checkpoints_system_prompt": True}
    assert checkpoints.disk_set([7, 13, 18], settings) == {7}
    settings["checkpoints_system_prompt"] = False
    assert checkpoints.disk_set([7, 13, 18], settings) == set()
    settings["checkpoints_disk_gb"] = 5
    assert checkpoints.disk_set([7, 13, 18], settings) == {7, 13, 18}


def test_the_tier_keeps_no_full_copies_of_its_own():
    # the conversation's cache is the in-memory checkpoint; ``checkpoints`` counts its marks
    manager = checkpoints.manager_for({"checkpoints": 5}, spec_model(checkpoints=True))
    assert manager is not None and manager._exact_cache_max == 0


def test_the_tier_reserves_the_headroom_flow_sets_aside():
    # mlx-vlm's own reserve is a tenth of the machine's working set -- more than a constrained run
    # leaves free, so every store is skipped and the tier empties between turns
    model = spec_model()
    for headroom in (256, 512):
        manager = checkpoints.manager_for(
            {"checkpoints": 5, "memory_limit_headroom_mb": headroom}, model)
        assert manager.memory_reserve_bytes == int(headroom / 1000 * (1 << 30))


def test_an_architecture_that_refuses_the_prefix_cache_gets_no_manager():
    assert checkpoints.manager_for({"checkpoints": 5}, spec_model(checkpoints=False)) is None
    assert checkpoints.manager_for({"checkpoints": 0}, spec_model()) is not None
