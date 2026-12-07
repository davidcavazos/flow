"""Tool calls a model wrote without the parser's wrapper markers.

Qwen-family models sometimes omit the wrapper tokens around a call. llama.cpp's parser for the
format treats the full ``<function=name>`` opener -- the name being a declared tool -- as a
trigger too, on the reasoning that ``<function`` alone occurs in ordinary content (a C++
``#include`` for one). Rather than carry a second parser, the text is rewritten into the wrapped
form before anything looks at it -- the way a compiler inserts a missing semicolon -- so one
parser and one view of the text serve both shapes.
"""

import re

CLOSE = "</function>"


def _opener(tools):
    """``<function=name>`` for each declared tool, or None when there are none."""
    names = _names(tools)
    if not names:
        return None
    return re.compile("<function=(?:" + "|".join(re.escape(n) for n in names) + r")>")


def _names(tools):
    return sorted({(t.get("function") or {}).get("name") or "" for t in tools or []} - {""})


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