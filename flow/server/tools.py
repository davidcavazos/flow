"""Tool-call conventions, as pure transformations.

Two jobs, both text-in/text-out:

- **routing** -- which parser owns a model's chat template. Adapted from mlx-vlm 0.8.3
  (``tools/registry.py``: ``_infer_tool_parser``, ``_template_text``); the parser table itself
  (``SPECS``) stays mlx-vlm's public data, reached through :mod:`flow.server.mlx`.
- **bare calls** -- Qwen-family models sometimes omit the wrapper markers around a call. Rather
  than carry a second parser, the text is rewritten into the wrapped form before anything looks at
  it -- the way a compiler inserts a missing semicolon -- so one parser and one view of the text
  serve both shapes.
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
# a bare value for a tool's one parameter, a nameless function tag, a bare name>...</name> tag,
# a name on its own line, and the invoke spelling of a parameter (<parameter name="k">v</parameter>)
_TOOL_MARKER = re.compile(r"</?tool_call>")
_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)
_NAME_TAG = re.compile(r"<(?:function|function_calls|invoke)\s*=?\s*(?:name=\s*)?\s*\"?([^\">\s]+)\"?>")
_NAME_BODY = re.compile(r"<(function|invoke)\s*>([^<\n]+)</\1>")
_BARE_TAG = re.compile(r"^\s*([A-Za-z_]\w*)>")
_NAME_LINE = re.compile(r"^([A-Za-z_]\w*)\s*$", re.MULTILINE)
# the close is optional: an unclosed last parameter runs to the call's close or the end of it,
# as the parser's own does
_XML_PARAM = re.compile(r"<parameter\s*(?:=|\bname=\s*)\"?([^\"\s>]+)\"?\s*>"
                        r"(.*?)(?:</(?:parameter|function)>|<parameter|\Z)", re.DOTALL)
_FIRST_LINE = re.compile(r"^\s*(\S.*?)\s*$", re.MULTILINE)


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
    if match:
        name, text = match.group(1), text[match.end():]
        if name not in _names(tools):     # not a declared tool: the tag is not a name
            name = ""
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
    args = _json_object(text) or _xml_args(text) or _lone_value(text, tools, name)
    if args is None and name:
        return {"name": name, "arguments": {}}   # a declared name in a call tag is a call, with
    if args is None:
        return None
    return {"name": name or _infer_name(args, tools), "arguments": args}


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
OPENERS = (("<function=", ">"), ("<function_calls=", ">"), ('<invoke name="', '">'))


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
        self.holdables = [p for p in (self.start, self.end, CLOSE) if p]
        self.holdables += [pre + n + suf for n in _names(tools) for pre, suf in OPENERS]
        self.holdables += ["</invoke>"] + list(FUNCTION_CALLS)
        self.buf = ""
        self.state = "text"          # text | wrapped | bare | closing | bareclosing

    def feed(self, text, last=False):
        self.buf += text or ""
        out = []
        while True:
            before, bstate = self.buf, self.state
            step = {"text": self._text, "wrapped": self._wrapped, "bare": self._bare,
                    "closing": self._closing, "bareclosing": self._bareclosing}[self.state]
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
        out = self.buf[:i] + self.start      # the start marker opens both shapes
        # wrapped: the matched start marker is consumed; bare: the opener stays in the buffer
        self.buf = self.buf[i + len(self.start):] if kind == "wrapped" else self.buf[i:]
        self.state = kind
        return out

    def _wrapped(self, last):
        # inside the markers: pass through until the end marker, or a close the model left open
        i = self.buf.find(self.end) if self.end else -1
        j = self.buf.find(CLOSE)
        # a bare-name tag closes with its own name, not </function>. An inner </parameter>, and the
        # end marker itself (which ends the call outright), are not the close to look for
        closes = [(j, len(CLOSE))] if j >= 0 else []
        m = _CLOSE_TAG.search(self.buf)
        while m:
            if m.group(0) in ("</parameter>", self.end):
                m = _CLOSE_TAG.search(self.buf, m.end())
                continue
            closes.append((m.start(), len(m.group(0))))
            break
        if self.end and i >= 0 and (not closes or i < min(c[0] for c in closes)):
            out = self.buf[:i + len(self.end)]
            self.buf = self.buf[i + len(self.end):]
            self.state = "text"
            return out
        if closes:
            at, length = min(closes)
            out = self.buf[:at + length]
            self.buf = self.buf[at + length:]
            self.state = "closing"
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
            self.state = "bareclosing"
            return out
        return self._flush(last)

    def _closing(self, last):
        # just after a close in a wrapped call: the end marker may follow, past whitespace;
        # if it does not, the whitespace is the call's tail and the end marker goes after it
        k = self._whitespace()
        if self.end and self.buf[k:].startswith(self.end):
            out = self.buf[:k + len(self.end)]      # the call's tail: whitespace + end marker
            self.buf = self.buf[k + len(self.end):]
            self.state = "text"
            return out
        if last or (not self._could_grow_into_end(self.buf[k:])
                    and not self._could_grow_into(self.buf[k:], FUNCTION_CALLS[1])):
            out = self.buf[:k] + self.end
            self.buf = self.buf[k:]
            self.state = "text"
            return out
        return ""                      # wait for more text to decide

    def _bareclosing(self, last):
        # just after a close in a bare call: same look-ahead, but the whitespace separates
        # calls -- the end marker goes right after the close, and the whitespace is text
        k = self._whitespace()
        if self.end and self.buf[k:].startswith(self.end):
            out = self.buf[:k + len(self.end)]
            self.buf = self.buf[k + len(self.end):]
            self.state = "text"
            return out
        if last or not self._could_grow_into_end(self.buf[k:]):
            out = self.end
            self.state = "text"
            return out
        return ""

    def _could_grow_into_end(self, rest: str) -> bool:
        """True when ``rest`` is a prefix of the end marker -- it could still grow into it, so the
        marker is not yet ruled out and more text must be waited for."""
        return bool(self.end) and rest.startswith(self.end[:len(rest)])

    def _could_grow_into(self, rest: str, marker: str) -> bool:
        """True when ``rest`` is a prefix of ``marker`` -- it could still grow into it."""
        return bool(marker) and rest.startswith(marker[:len(rest)])

    def _whitespace(self):
        k = 0
        while k < len(self.buf) and self.buf[k] in "\n \t":
            k += 1
        return k

    def _flush(self, last):
        """Emit what is stable; hold back a suffix that could still grow into a marker."""
        if last:
            out, self.buf = self.buf, ""
            return out
        held = self._held()
        out = self.buf[:len(self.buf) - len(held)]
        self.buf = held
        return out

    def _held(self):
        """The longest suffix of the buffer that is a prefix of a holdable -- the part that could
        still grow into a marker and must not be emitted until it resolves."""
        best = ""
        for p in self.holdables:
            for length in range(min(len(self.buf), len(p)), 0, -1):
                if self.buf.endswith(p[:length]):
                    if length > len(best):
                        best = self.buf[len(self.buf) - length:]
                    break
        return best

