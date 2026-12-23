"""Every tool-call format flow reads, at every chunk size.

One format per test, run at every chunk size -- a token boundary can fall anywhere, including
inside a marker, a tag or a parameter's value. Each case asserts the same three things: the call
arrives with its arguments, no markup reaches the answer, and nothing is left held.
"""

import pytest

from flow.server import parse

# the markers the model writes: the thinking pair and the call pair
OPEN, CLOSE = chr(60) + "tool_call" + chr(62), chr(60) + "/tool_call" + chr(62)
TEMPLATE = "you write calls as " + OPEN + "\n<function=NAME>\n...\n"
LEAD = "The user wants the file read.\n"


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


def tool(name="read_file", **params):
    """A declared tool: one parameter per keyword, all strings."""
    return {"type": "function",
            "function": {"name": name,
                         "parameters": {"type": "object",
                                        "properties": {k: {"type": "string"}
                                                       for k in params or {"path": None}}}}}


TOOLS = [tool()]

# the formats, as the call body between the markers, and the call each must produce
ARG = '{"path": "README.md"}'
FORMATS = {
    "param-block": ("<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>",
                    [("read_file", ARG)]),
    "param-equals": ("<function=read_file>\n<parameter=path>README.md</parameter>\n</function>",
                     [("read_file", ARG)]),
    "param-name": ("<function=read_file>\n<parameter name=\"path\">README.md</parameter>\n</function>",
                   [("read_file", ARG)]),
    "inline-named": ('<function=read_file> {"path": "README.md"} </function>',
                     [("read_file", ARG)]),
    "inline-anon": ("<function>\n{\"path\": \"README.md\"}\n</function>", [("read_file", ARG)]),
    "name-tag": ("<read_file>\n{\"path\": \"README.md\"}\n</read_file>", [("read_file", ARG)]),
    "name-tag-params": ("<read_file>\n<parameter name=\"path\">README.md</parameter>\n</read_file>",
                        [("read_file", ARG)]),
    "name-body": ("<function>read_file</function>", [("read_file", "{}")]),
    "name-line": ("read_file\n{\"path\": \"README.md\"}\n</read_file>", [("read_file", ARG)]),
    "bare-tag": ("read_file>\n{\"path\": \"README.md\"}\n</read_file>", [("read_file", ARG)]),
    "invoke": ('<invoke name="read_file">\n<parameter name="path">README.md</parameter>\n</invoke>',
               [("read_file", ARG)]),
    "invoke-newline": ('<invoke name="read_file">\n<parameter name="path">\nREADME.md\n'
                       "</parameter>\n</invoke>", [("read_file", ARG)]),
    "function-call": ("<function_call>\n<name>read_file</name>\n"
                      '<arguments> {"path": "README.md"} </arguments>\n</function_call>',
                      [("read_file", ARG)]),
    "function-body": ("<function_calls>\n<function>read_file</function>\n"
                      '<parameter name="path">README.md</parameter>\n</function_calls>',
                      [("read_file", ARG)]),
    "json-array": ('[\n  {"name": "read_file", "input": {"path": "README.md"}}\n]',
                   [("read_file", ARG)]),
    "json-object": ('{"name": "read_file", "arguments": {"path": "README.md"}}',
                    [("read_file", ARG)]),
    "json-parameters": ('[{"name": "read_file", "parameters": {"path": "README.md"}}]',
                        [("read_file", ARG)]),
    "lone-value": ("<function=read_file>\nREADME.md\n</function>", [("read_file", ARG)]),
    "lone-value-fc": ("<function_calls=read_file>\nREADME.md\n</function>", [("read_file", ARG)]),
    "wrapper": ("<function_calls>\n<function=read_file>\n<parameter=path>\nREADME.md\n"
                "</parameter>\n</function>\n</function_calls>", [("read_file", ARG)]),
    "nested-marker": ("read_file\n\n" + OPEN + "\n{\"path\": \"README.md\"}\n</read_file>",
                      [("read_file", ARG)]),
}
CHUNKS = (1, 2, 3, 5, 8, 16, 64)


def _chunks(text: str, size: int):
    """Split ``text`` into chunks of ``size`` characters -- a tokenizer's token boundary."""
    return [text[i:i + size] for i in range(0, len(text), size)]


def _stream(text: str, tools=TOOLS):
    """``(contents, reasonings, streamed args, finish)`` for one streaming run of ``text``."""
    parser = parse.StreamParser(Tok(), tools, "", {})
    contents, reasonings, streamed = [], [], []
    for i, chunk in enumerate(_chunks(text, 1)):
        message = parser.feed(chunk, last=(i == len(text) - 1))
        if message is None:
            continue
        contents.append(message.content or "")
        reasonings.append(message.reasoning_content or "")
        streamed += message.tool_calls or []
    args = "".join(c["function"].get("arguments", "") for c in streamed)
    return "".join(contents), "".join(reasonings), args, parser.finish(text)


def _calls(finish):
    return [(c["function"]["name"], c["function"]["arguments"]) for c in finish.all_calls]


@pytest.mark.parametrize("size", CHUNKS)
@pytest.mark.parametrize("name", sorted(FORMATS))
def test_a_format_streams_whole(name, size):
    """One format, cut at every chunk size: the call streams, the arguments are intact."""
    body, expected = FORMATS[name]
    text = LEAD + OPEN + "\n" + body + "\n" + CLOSE
    parser = parse.StreamParser(Tok(), TOOLS, "", {})
    contents, streamed = [], []
    chunks = _chunks(text, size)
    for i, chunk in enumerate(chunks):
        message = parser.feed(chunk, last=(i == len(chunks) - 1))
        if message is None:
            continue
        contents.append(message.content or "")
        streamed += message.tool_calls or []
    finish = parser.finish(text)
    assert _calls(finish) == expected, (name, size, _calls(finish))
    # what streamed is what the client keeps: the arguments have to be there, not only at the end
    args = "".join(c["function"].get("arguments", "") for c in streamed)
    assert args == "".join(a for _, a in expected), (name, size, args)
    assert finish.warning == "", (name, size, finish.warning)
    assert "".join(contents).strip() == LEAD.strip(), (name, size, contents)


@pytest.mark.parametrize("name", sorted(FORMATS))
def test_a_format_parses_whole(name):
    """The same format through the whole-answer parse: the same call, and no markup left."""
    body, expected = FORMATS[name]
    reasoning, content, calls = parse.parse(LEAD + OPEN + "\n" + body + "\n" + CLOSE,
                                            Tok(), TOOLS, "", {})
    assert [(c["function"]["name"], c["function"]["arguments"]) for c in calls] == expected, name
    assert content == LEAD.strip(), (name, content)


@pytest.mark.parametrize("size", CHUNKS)
def test_two_calls_in_one_turn(size):
    """Two calls in one turn: both arrive, and neither swallows the other's start marker."""
    body = "<function=read_file>\n<parameter name=\"path\">README.md</parameter>\n</read_file>"
    text = LEAD + OPEN + "\n" + body + "\n" + OPEN + "\n" + body + "\n" + CLOSE
    parser = parse.StreamParser(Tok(), TOOLS, "", {})
    for i, chunk in enumerate(_chunks(text, size)):
        parser.feed(chunk, last=(i == len(text) - 1))
    finish = parser.finish(text)
    assert _calls(finish) == [("read_file", ARG)] * 2, (size, _calls(finish))
    assert finish.warning == "", (size, finish.warning)


@pytest.mark.parametrize("size", CHUNKS)
def test_two_json_calls_in_one_turn(size):
    """A JSON array of two calls: both arrive, with their arguments."""
    text = (LEAD + OPEN + "\n["
            + '{"name": "read_file", "input": {"path": "a"}}, '
            + '{"name": "read_file", "input": {"path": "b"}}]\n' + CLOSE)
    parser = parse.StreamParser(Tok(), TOOLS, "", {})
    chunks = _chunks(text, size)
    for i, chunk in enumerate(chunks):
        parser.feed(chunk, last=(i == len(chunks) - 1))
    finish = parser.finish(text)
    assert _calls(finish) == [("read_file", '{"path": "a"}'),
                              ("read_file", '{"path": "b"}')], (size, _calls(finish))
    assert finish.warning == "", (size, finish.warning)


@pytest.mark.parametrize("size", CHUNKS)
def test_prose_after_a_call_is_the_answer(size):
    """A call, then the model's end marker, then prose: the marker opens nothing."""
    text = (LEAD + OPEN + "\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n"
            "</function>\n" + CLOSE + "The file is a README.\n")
    parser = parse.StreamParser(Tok(), TOOLS, "", {})
    contents = []
    for i, chunk in enumerate(_chunks(text, size)):
        message = parser.feed(chunk, last=(i == len(text) - 1))
        if message is not None:
            contents.append(message.content or "")
    finish = parser.finish(text)
    assert _calls(finish) == [("read_file", ARG)], (size, _calls(finish))
    assert finish.warning == "", (size, finish.warning)
    assert " ".join("".join(contents).split()) == " ".join((LEAD + "The file is a README.").split())


@pytest.mark.parametrize("size", CHUNKS)
def test_a_call_cut_short_is_still_delivered(size):
    """A call the run cut short: the end of the run closes it, so the call is delivered and no
    markup is left in the answer."""
    text = LEAD + OPEN + "\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n"
    parser = parse.StreamParser(Tok(), TOOLS, "", {})
    contents = []
    chunks = _chunks(text, size)
    for i, chunk in enumerate(chunks):
        message = parser.feed(chunk, last=(i == len(chunks) - 1))
        if message is not None:
            contents.append(message.content or "")
    finish = parser.finish(text)
    assert _calls(finish) == [("read_file", ARG)], (size, _calls(finish))
    assert finish.warning == "", (size, finish.warning)
    assert "".join(contents).strip() == LEAD.strip(), (size, contents)