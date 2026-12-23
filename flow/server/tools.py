"""Tool-call conventions, as pure transformations.

Two jobs, both text-in/text-out:

- **routing** -- which parser owns a model's chat template. Adapted from mlx-vlm 0.8.3
  (``tools/registry.py``: ``_infer_tool_parser``, ``_template_text``); the parser table itself
  (``SPECS``) stays mlx-vlm's public data, reached through :mod:`flow.server.mlx`.
- **bare calls** -- Qwen-family models sometimes omit the wrapper markers around a call. Rather
  than carry a second parser, the text is rewritten into the wrapped form before anything looks at
  it -- the way a compiler inserts a missing semicolon -- so one parser and one view of the text
  serve both shapes.

The parser reads ``<function=NAME>`` and ``<parameter=K>``; everything else below is a shape the
qwen family improvises, read by :func:`_improvised` when the parser's own reading comes up empty.
Each is shown as the call body, between the parser's call markers::

    <function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>       the parser's own
    <function=NAME>\n<parameter name="K">V</parameter>\n</function>     a parameter with a name attribute
    <function=NAME>\nV\n</function>                            a lone value, for a one-parameter tool
    <function_calls=NAME>\nV\n</function>                      the same, the wrapper spelling
    <function=NAME> {"K": "V"} </function>            arguments as inline JSON, the name on the tag
    <function>\n{"K": "V"}\n</function>                       inline JSON, no name on the tag
    <function>NAME</function>                    a name between tags, the equals sign dropped
    <NAME>\n{"K": "V"}\n</NAME>                           the tool's own name as a tag
    NAME\n{"K": "V"}\n</NAME>                             a name on its own line
    NAME>\n{"K": "V"}\n</NAME>                          the same, the tag left open
    <invoke name="NAME">\n<parameter name="K">V</parameter>\n</invoke>
    <function_call>\n<name>NAME</name>\n<arguments>{"K": "V"}</arguments>\n</function_call>
    <function_calls>\n...a call...\n</function_calls>            a wrapper the parser does not read
    [{"name": "NAME", "input": {"K": "V"}}]             calls as JSON, no tags at all

Any of them may close with the tool's name instead of ``</function>``, may leave the last parameter
unclosed, and may carry no arguments at all -- a call with a declared name and nothing else is a
call. :mod:`tests/test_tools.py` runs every one of them at every chunk size; a shape that fails in
use is saved to ``~/.flow/errors/tool_calls`` by :func:`flow.server.app.capture`.
"""

import json
import re
from typing import Optional

from .mlx import SPECS, load_tool_module

_BY_NAME = {spec.name: spec for spec in SPECS}

# the close marker a bare call ends on
CLOSE = "</function>"

# any closing tag: a bare-name call ends with its own name, not </function>
_CLOSE_TAG = re.compile(r"</\w+>")

# an inner wrapper some qwen-family models write around a call's body: the XML parser reads the
# body as ``<function=...>...</function>``, so the wrapper is protocol and is dropped
FUNCTION_CALLS = ("<function_calls>", "</function_calls>")


# -- routing --------------------------------------------------------------------

def template_text(chat_template) -> Optional[str]:
    """The template string tool-call detection reads. A tokenizer may carry several named
    templates (a dict, or a list of ``{name, template}``); the ``tool_use`` variant is the one
    rendered when tools are passed, so it is authoritative, then ``default``, then any."""
    if isinstance(chat_template, str):
        return chat_template
    if isinstance(chat_template, list):
        chat_template = {entry.get("name"): entry.get("template")
                         for entry in chat_template if isinstance(entry, dict)}
    if isinstance(chat_template, dict):
        for key in ("tool_use", "default"):
            if isinstance(chat_template.get(key), str):
                return chat_template[key]
        return next((v for v in chat_template.values() if isinstance(v, str)), None)
    return None


def infer_tool_parser(chat_template, override: Optional[str] = None) -> Optional[str]:
    """The parser name for this chat template, or None when no format matches. An override is
    validated against the table and returned as-is."""
    if override is not None:
        if override not in _BY_NAME:
            raise ValueError(f"unknown tool parser override: {override!r}")
        return override
    text = template_text(chat_template)
    if text is None:
        return None
    matches = [spec for spec in SPECS if spec.matches(text)]
    return max(matches, key=lambda spec: spec.priority).name if matches else None


def parser_module(name: str):
    """The parser module mlx-vlm ships for this name."""
    return load_tool_module(name)


def parser_for(tokenizer, override=None):
    """The tool parser for this tokenizer's chat template, or None if it has no format. A request's
    ``tool_parser`` names one outright, when it carries one."""
    name = infer_tool_parser(tokenizer.chat_template, override)
    if not name:
        return None
    module = parser_module(name)
    return ParserWrapper(module) if name == "qwen3_coder" else module


# the call shapes the qwen family improvises beyond its parser's own: inline JSON arguments,
# a bare value for a tool's one parameter, a nameless function tag, the tool's own name as a tag
# (<bash>), a name in a <name> tag, a bare name>...</name> tag, a name on its own line, and the
# invoke spelling of a parameter (<parameter name="k">v</parameter>)
_TOOL_MARKER = re.compile(r"</?tool_call>")
_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)
_CALL_TAG = "function_calls|function_call|function|invoke"
_NAME_TAG = re.compile(r"<(?:" + _CALL_TAG + r")\s*=?\s*(?:name=\s*)?\s*\"?([^\">\s]+)\"?>")
_NAME_ONLY_TAG = re.compile(r"<([A-Za-z_]\w*)\s*>")
_NAME_BODY = re.compile(r"<(" + _CALL_TAG + r"|name)\s*>([^<\n]+)</\1>")
_BARE_TAG = re.compile(r"^\s*([A-Za-z_]\w*)>")
_NAME_LINE = re.compile(r"^([A-Za-z_]\w*)\s*$", re.MULTILINE)
# the close is optional: an unclosed last parameter runs to the call's close or the end of it,
# as the parser's own does
_XML_PARAM = re.compile(r"<parameter\s*(?:=|\bname=\s*)\"?([^\"\s>]+)\"?\s*>"
                        r"(.*?)(?:</(?:parameter|function)>|<parameter|\Z)", re.DOTALL)
_FIRST_LINE = re.compile(r"^\s*(\S.*?)\s*$", re.MULTILINE)
# a parameter block: a tag inside one is the value's, not the call's
_PARAMETER = re.compile(r"<parameter\b")
_PARAMETER_CLOSE = re.compile(r"</parameter\s*>")
_PARTIAL_TAG = re.compile(r"</?\w*$")


# a name written between tags is the parser's own spelling with the equals sign dropped
_INLINE_NAME = re.compile(r"<function>\s*([^<\n]+)\s*</function>")


def _inline(text: str, names) -> str:
    """``<function>NAME</function>`` written as ``<function=NAME>``, so the call has one shape.
    The streaming parser reads the equals spelling; anything else is left alone."""
    return _INLINE_NAME.sub(
        lambda m: f"<function={m.group(1).strip()}>" if m.group(1).strip() in names else m.group(0),
        text)


def _closer(tools):
    """The tags that close a call: the spellings a call opens with, and a tool's own name. Any
    other tag belongs to the call's body -- a <name> or an <arguments> tag is not a close."""
    names = "".join("|" + re.escape(n) for n in _names(tools))
    return re.compile(r"</(?:" + _CALL_TAG + names + r")\s*>")


class ParserWrapper:
    """A tool parser that also reads the call shapes the qwen family improvises. The canonical
    shape goes to the wrapped parser; an improvised one, or a canonical call with no arguments,
    is read here."""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)

    def parse_tool_call(self, body, tools=None):
        try:
            call = self._module.parse_tool_call(body, tools)
        except Exception:
            call = None
        if call is not None and _has_arguments(call):
            return call
        improvised = _improvised(body, tools)
        if improvised is not None:
            return improvised
        if call is not None:
            return call
        raise ValueError("No function provided.")


def _has_arguments(call) -> bool:
    """Whether a parsed call carries any arguments."""
    if isinstance(call, list):
        return any(_has_arguments(c) for c in call)
    return bool((call or {}).get("arguments"))


def _improvised(body: str, tools):
    """An OpenAI call from an improvised body, or None when nothing parses.

    The tool-call markers are protocol, not part of the call: they are stripped, then the function
    name is read from a function or invoke tag -- as an attribute or between the tags -- a bare
    name tag, or a name on its own line, and the arguments from an inline JSON object or from
    parameter tags.
    """
    text = _TOOL_MARKER.sub("", body)
    name = ""
    match = _NAME_TAG.search(text)
    if match and match.group(1) not in _names(tools):
        match = None                     # not a declared tool: the tag is not a name
    if match:
        name, text = match.group(1), text[match.end():]
    elif (found := _NAME_ONLY_TAG.search(text)) and found.group(1) in _names(tools):
        name, text = found.group(1), text[found.end():]     # the tool's own name as the call's tag
    elif (match := _NAME_BODY.search(text)) and match.group(2).strip() in _names(tools):
        name, text = match.group(2).strip(), text[match.end():]
    else:
        match = _BARE_TAG.search(text)
        if match:
            name, text = match.group(1), text[match.end():]
        else:
            match = _NAME_LINE.search(text)
            if match:
                name, text = match.group(1), text[:match.start()] + text[match.end():]
    calls = _json_calls(text, tools)
    if calls:
        return calls[0] if len(calls) == 1 else calls
    args = _json_object(text) or _xml_args(text) or _lone_value(text, tools, name)
    if args is None and name:
        return {"name": name, "arguments": {}}   # a declared name in a call tag is a call, with
    if args is None:
        return None
    return {"name": name or _infer_name(args, tools), "arguments": args}


_JSON_ARRAY = re.compile(r"\[.*\]", re.DOTALL)


def _json_calls(text: str, tools):
    """Calls written as JSON -- ``[{"name": N, "input": {...}}, ...]``, or one such object. The
    arguments key is the model's own: input, arguments and parameters all appear. Only a declared
    tool counts, so prose that happens to be JSON is not a call."""
    for pattern in (_JSON_ARRAY, _JSON_OBJ):
        match = pattern.search(text)
        if match is None:
            continue
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        entries = value if isinstance(value, list) else [value]
        calls = [{"name": entry["name"].strip(),
                  "arguments": entry.get("input") or entry.get("arguments")
                  or entry.get("parameters") or {}}
                 for entry in entries
                 if isinstance(entry, dict) and isinstance(entry.get("name"), str)
                 and entry["name"].strip() in _names(tools)]
        if calls:
            return calls
    return []


def _xml_args(text: str):
    """The arguments in ``text``'s parameter tags, or None when it carries none."""
    args = {m.group(1): m.group(2).strip("\n") for m in _XML_PARAM.finditer(text)}
    return args or None


def _lone_value(text: str, tools, name: str):
    """A bare value as the one parameter of the named tool -- a model that skips the parameter
    tags writes ``<function=NAME>\nvalue``, or the name's tool when it names none."""
    match = _FIRST_LINE.search(text)
    if not match:
        return None
    for tool in tools or []:
        function = tool.get("function") or {}
        params = ((function.get("parameters") or {}).get("properties") or {})
        if name and function.get("name") != name:
            continue
        if len(params) == 1:
            return {next(iter(params)): match.group(1)}
    return None


def _json_object(text: str):
    """The JSON object in ``text``, or None."""
    match = _JSON_OBJ.search(text)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _infer_name(args: dict, tools) -> str:
    """The declared tool whose parameters match the call's keys, or "" when none does."""
    best, best_score = "", 0
    for tool in tools or []:
        params = ((tool.get("function") or {}).get("parameters") or {}).get("properties") or {}
        score = len(set(params) & set(args))
        if score > best_score:
            best, best_score = (tool.get("function") or {}).get("name", ""), score
    return best


# -- bare calls -----------------------------------------------------------------

def _names(tools):
    return sorted({(t.get("function") or {}).get("name") or "" for t in tools or []} - {""})


# the openers a call can be written with, per tool name: (prefix, suffix)
OPENERS = (("<function=", ">"), ("<function_calls=", ">"), ('<invoke name="', '">'), ("<", ">"))


def _opener(tools):
    """The call opener for each declared tool, or None when there are no tools."""
    names = _names(tools)
    if not names:
        return None
    alt = "|".join(re.escape(n) for n in names)
    return re.compile("|".join(r"" + pre + alt + suf for pre, suf in OPENERS))


# -- tool_choice -----------------------------------------------------------------

REQUIRED = ("You must call one of the available functions to answer the user's request. "
            "Do not answer directly without calling a function.")


def choice(messages: list, tools, tool_choice) -> tuple:
    """``(messages, tools)`` for this request's ``tool_choice``: ``none`` drops the tools, a named
    function keeps only it, and a forced choice steers the model with an instruction. Adapted from
    mlx-vlm 0.8.3 (``tools/policy.py``); raises ValueError on a choice that cannot be served."""
    if tool_choice is None:
        return messages, tools
    if hasattr(tool_choice, "model_dump"):
        tool_choice = tool_choice.model_dump(exclude_none=True)
    if isinstance(tool_choice, str):
        if tool_choice == "none":
            return messages, None
        if tool_choice == "auto":
            return messages, tools
        if tool_choice != "required":
            raise ValueError(f"unknown tool_choice {tool_choice!r}")
        if not tools:
            raise ValueError("tool_choice 'required' needs at least one tool")
        return _steer(messages, REQUIRED), tools
    name = (tool_choice.get("function") or {}).get("name")
    selected = [t for t in tools or [] if (t.get("function") or {}).get("name") == name]
    if not selected:
        raise ValueError(f"tool_choice references unknown function {name!r}")
    return _steer(messages, f"You must call the {name!r} function to answer the user's request. "
                            "Do not call any other function and do not answer directly."), selected


def _steer(messages: list, instruction: str) -> list:
    """The conversation with the instruction folded into the system message, or appended to the
    last user message when there is no system turn to fold it into."""
    out = [dict(m) for m in messages]
    for message in out:
        if message.get("role") == "system":
            message["content"] = f"{message.get('content') or ''}\n\n{instruction}".strip()
            return out
    for message in reversed(out):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            message["content"] = f"{message['content']}\n\n{instruction}".strip()
            return out
    return [{"role": "system", "content": instruction}, *out]


def for_parser(module, tools):
    """The wrapper for this parser, or None -- only the qwen XML format has the bare shape."""
    if module is None or getattr(module, "__name__", "").rsplit(".", 1)[-1] != "qwen3_coder":
        return None
    if not _names(tools):
        return None
    return Wrapper(module.tool_call_start, module.tool_call_end, tools)


def wrap(text: str, module, tools) -> str:
    """The text with bare calls rewritten into the wrapped form -- the non-streaming path."""
    wrapper = for_parser(module, tools)
    return wrapper.feed(text, last=True) if wrapper else text


class Wrapper:
    """Inserts the parser's start/end markers around bare calls, one chunk at a time.

    A call that already carries the markers passes through untouched, and a ``function_calls``
    wrapper around the body is dropped -- it is protocol the parser does not read. A chunk boundary
    is safe: text that could still grow into a marker or an opener is held until it resolves.
    """

    def __init__(self, start, end, tools):
        self.start, self.end = start or "", end or ""
        self.pat = _opener(tools)
        self.closer = _closer(tools)
        self.names = _names(tools)
        self.holdables = [p for p in (self.start, self.end, CLOSE) if p]
        self.holdables += [pre + n + suf for n in _names(tools) for pre, suf in OPENERS]
        self.holdables += ["</invoke>"] + list(FUNCTION_CALLS)
        self.buf = ""
        self.state = "text"          # text | wrapped | bare | closing
        self.in_parameter = False    # inside a parameter's value: its tags are not the call's

    def feed(self, text, last=False):
        # a name written between tags is the parser's spelling with the equals sign dropped, and
        # the close scan would read it as the call's close -- so it is put back first
        self.buf = _inline(self.buf + (text or ""), self.names)
        out = []
        while True:
            before, bstate = self.buf, self.state
            step = {"text": self._text, "wrapped": self._wrapped, "bare": self._bare,
                    "closing": self._closing}[self.state]
            out.append(step(last))
            if last and not self.buf and self.state == "text":
                break
            if self.buf == before and self.state == bstate:
                break                # the state waits for more text (or is done)
        return "".join(out).replace(FUNCTION_CALLS[0], "").replace(FUNCTION_CALLS[1], "")

    def _text(self, last):
        cands = []
        if self.start:
            i = self.buf.find(self.start)
            if i >= 0:
                cands.append((i, "wrapped"))
        if self.pat:
            m = self.pat.search(self.buf)
            if m:
                cands.append((m.start(), "bare"))
        if not cands:
            return self._flush(last)
        i, kind = min(cands)
        if kind == "wrapped" and last and not self.buf[i + len(self.start):].strip():
            return self.buf[:i]              # a marker with no call after it opens nothing
        self.in_parameter = False
        out = self.buf[:i] + self.start      # the start marker opens both shapes
        # wrapped: the matched start marker is consumed; bare: the opener stays in the buffer
        self.buf = self.buf[i + len(self.start):] if kind == "wrapped" else self.buf[i:]
        self.state = kind
        return out

    def _wrapped(self, last):
        # inside the markers: pass through until the end marker, or the close the model left open
        i = self.buf.find(self.end) if self.end else -1
        m = self.closer.search(self.buf, self._scan_from(self.buf, last))
        while m and m.group(0) == self.end:      # the end marker ends the call, not as a close
            m = self.closer.search(self.buf, m.end())
        if self.end and i >= 0 and (m is None or i < m.start()):
            out = self.buf[:i + len(self.end)]
            self.buf = self.buf[i + len(self.end):]
            self.state = "text"
            return out
        if m is not None:
            out = self.buf[:m.end()]
            self.buf = self.buf[m.end():]
            self.state = "closing"
            return out
        if last:
            # the run ended inside the call: close it, so what was written is delivered rather
            # than held. A call the run cut short mid-value still parses -- the parser reads an
            # unclosed last parameter
            out, self.buf = self.buf + self.end, ""
            self.state = "text"
            return out
        return self._flush(last)

    def _bare(self, last):
        # a bare call: the start marker is already inserted; wait for the close -- </function>, or
        # </invoke> for the invoke spelling -- then add the end marker
        hits = [(self.buf.find(c), len(c)) for c in (CLOSE, "</invoke>") if self.buf.find(c) >= 0]
        if hits:
            i, length = min(hits)
            out = self.buf[:i + length]
            self.buf = self.buf[i + length:]
            self.state = "closing"
            return out
        return self._flush(last)

    def _scan_from(self, text: str, last: bool) -> int:
        """Where this call's close can be read from: past a parameter block, whose tags belong to
        the value. A block still open hides the rest of the text -- a value holds anything, and the
        rest of it is on the way. At the end of the run nothing is on the way, so the first tag is
        the close."""
        if self.in_parameter:
            close = _PARAMETER_CLOSE.search(text)
            if close is None:
                return 0 if last else len(text)
            self.in_parameter = False
            return close.end()
        opener = _PARAMETER.search(text)
        if opener is None:
            return 0
        closed = _PARAMETER_CLOSE.search(text, opener.end())
        if closed is not None:
            return closed.end()
        self.in_parameter = True
        return 0 if last else len(text)

    def _closing(self, last):
        """Just after a close: the end marker goes right after it. The whitespace that follows is
        the tail between calls -- a call after this one opens with its own marker, and a marker the
        model wrote itself is the next call's start, not this call's end."""
        self.state = "text"
        return self.end

    def _flush(self, last):
        """Emit what is stable; hold back a suffix that could still grow into a marker."""
        if last:
            out, self.buf = self.buf, ""
            return out
        held = max(self._held(), self._held_name(), key=len)
        out = self.buf[:len(self.buf) - len(held)]
        self.buf = held
        return out

    def _held_name(self):
        """A ``<function>NAME</function>`` that has not closed yet: it is rewritten into the
        parser's own spelling as one piece, so the half of it must not be emitted."""
        at = self.buf.rfind("<function>")
        return self.buf[at:] if at >= 0 and "</function>" not in self.buf[at:] else ""

    def _held(self):
        """The longest suffix of the buffer that could still grow into a marker -- it must not be
        emitted until it resolves. A half-written tag counts: it may turn out to be the close."""
        best = ""
        for p in self.holdables:
            for length in range(min(len(self.buf), len(p)), 0, -1):
                if self.buf.endswith(p[:length]):
                    if length > len(best):
                        best = self.buf[len(self.buf) - length:]
                    break
        if (partial := _PARTIAL_TAG.search(self.buf)) and len(partial.group(0)) > len(best):
            best = partial.group(0)
        return best

