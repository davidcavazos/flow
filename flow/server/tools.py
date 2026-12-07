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

import re
from typing import Optional

from .mlx import SPECS, load_tool_module

_BY_NAME = {spec.name: spec for spec in SPECS}

# the close marker a bare call ends on
CLOSE = "</function>"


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


def parser_for(tokenizer):
    """The tool parser for this tokenizer's chat template, or None if it has no format."""
    name = infer_tool_parser(tokenizer.chat_template)
    return parser_module(name) if name else None


# -- bare calls -----------------------------------------------------------------

def _names(tools):
    return sorted({(t.get("function") or {}).get("name") or "" for t in tools or []} - {""})


def _opener(tools):
    """``<function=name>`` for each declared tool, or None when there are none."""
    names = _names(tools)
    return None if not names else re.compile(
        "<function=(?:" + "|".join(re.escape(n) for n in names) + r")>")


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

    A call that already carries the markers passes through untouched. A chunk boundary is safe:
    text that could still grow into a marker or an opener is held until it resolves.
    """

    def __init__(self, start, end, tools):
        self.start, self.end = start or "", end or ""
        self.pat = _opener(tools)
        self.holdables = [p for p in (self.start, self.end, CLOSE) if p]
        self.holdables += ["<function=" + n for n in _names(tools)]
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
        return "".join(out)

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
        if self.end and (i >= 0 and (j < 0 or i < j)):
            out = self.buf[:i + len(self.end)]
            self.buf = self.buf[i + len(self.end):]
            self.state = "text"
            return out
        if j >= 0:
            out = self.buf[:j + len(CLOSE)]
            self.buf = self.buf[j + len(CLOSE):]
            self.state = "closing"
            return out
        return self._flush(last)

    def _bare(self, last):
        # a bare call: the start marker is already inserted; wait for the close, then add the end
        i = self.buf.find(CLOSE)
        if i >= 0:
            out = self.buf[:i + len(CLOSE)]
            self.buf = self.buf[i + len(CLOSE):]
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
        if last or len(self.buf) > k:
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
        if last or len(self.buf) > k:
            out = self.end
            self.state = "text"
            return out
        return ""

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
        best = ""
        for length in range(1, min(len(self.buf),
                                   max((len(p) for p in self.holdables), default=0)) + 1):
            suffix = self.buf[-length:]
            if any(p.startswith(suffix) for p in self.holdables):
                best = suffix
        return best