"""The answer side, as transformations: the model's markup in, OpenAI structure out.

Two forms of the same job. :func:`parse` is the whole answer at once (the non-streaming path);
:class:`StreamParser` is it one chunk at a time, holding the splitter and call-parser state between
chunks (the streaming path). Both are pure of side effects -- a failed call parse comes back as
data (:attr:`StreamFinish.warning`), for the caller to log, not as an event from in here.

The splitter and the streaming state machines are mlx-vlm's (via :mod:`flow.server.mlx`); the
thinking split is flow's (:mod:`flow.server.thinking`); the bare-call rewrite and the parser
routing are :mod:`flow.server.tools`.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

from .mlx import (ChatMessage, ToolCallDeltaState, ToolCallStreamState, finish_content_streams,
                  make_response_stream_state, process_tool_calls, prompt_has_open_thinking,
                  strip_protocol_markers)
from .thinking import split_thinking
from .tools import CLOSE, for_parser, parser_for, wrap
from .wire import delta

# the markers a half-written call leaves behind when the run is cut short: the qwen family writes
# its calls as markers, and a call that never closed leaves the markup in the answer
MARKERS = ("<tool_call>", "</tool_call>", "<tool_call_open>", "<tool_call_close>",
           "<|tool_call|>", "<|end|>", "<tool_response>", "<tool_response_close>", "<|eot_id|>")


def _openers(module) -> tuple:
    return tuple(m for m in (getattr(module, "tool_call_start", None), "<function=") if m)


def _closures(module) -> tuple:
    return tuple(m for m in (getattr(module, "tool_call_end", None), "</function>") if m)


def _match(text: str, markers: tuple):
    """``(where, length)`` for the first of ``markers`` in ``text``, or None."""
    hits = [(text.index(m), len(m)) for m in markers if m in text]
    return min(hits) if hits else None


def _opens(text: str, module) -> bool:
    """True when the text opens a call that has not closed -- one still being written, or one the
    run cut short."""
    return _match(text, _openers(module)) is not None and _match(text, _closures(module)) is None


def _hold_prefix(text: str, markers: tuple) -> str:
    """The longest suffix of ``text`` that is a proper prefix of any marker -- the part held back
    until it either completes into a full marker or proves to be ordinary text."""
    best = ""
    for marker in markers:
        for length in range(min(len(text), len(marker) - 1), 0, -1):
            if text.endswith(marker[:length]):
                if length > len(best):
                    best = text[len(text) - length:]
                break
    return best


def _answer(text: Optional[str], module) -> Optional[str]:
    """Answer text out of text that carries call protocol: the parser's close marker and a marker
    the run never finished are protocol, not answer. A model can leave either outside a call."""
    text = (text or "").replace(CLOSE, "")
    for opener in _openers(module):          # a marker that opened nothing is protocol too
        text = text[len(opener):] if text.startswith(opener) else text
    held = _hold_prefix(text, _openers(module) + _closures(module))
    return text[:len(text) - len(held)].strip() or None


# a call body carries a tag or JSON; prose after a closed call does not
_CALL_BODY = re.compile(r"<(?:function|invoke|parameter|tool_call)\b|\{")


def _is_a_call(text: str) -> bool:
    """Whether held text is the body of a call the run cut short, and not prose the model wrote
    after one it finished."""
    return bool(_CALL_BODY.search(text))


def _cut(text: str) -> str:
    """The text up to the first markup marker -- what the model wrote before it started a call."""
    at = min((text.find(m) for m in MARKERS if text.find(m) >= 0), default=-1)
    return text[:at].strip() if at >= 0 else text.strip()


def parse(text: str, tokenizer, tools, prompt: str, settings: dict,
          structured: bool = False, parser: str = None) -> tuple:
    """``(reasoning, content, calls)`` -- what the model meant, stated the way OpenAI states it.

    The splitter takes the reasoning (its own field), the parser takes the calls (as data), and what
    is left is the answer. A generation prompt that already opened the thinking block is the normal
    case, so the split is told where the answer starts.

    ``structured`` is a grammar-constrained answer: it is all answer, so there is no thinking block
    to split off -- the grammar starts at the first token. ``parser`` is a request's ``tool_parser``,
    which names the parser outright instead of inferring one from the template.
    ``raw_response`` (a setting) returns the model's text as-is: no thinking split, no calls.
    """
    if settings.get("raw_response"):
        return None, text.strip() or None, []
    module = parser_for(tokenizer, parser)
    text = wrap(text, module, tools)      # bare calls take the wrapped form
    start, end = settings.get("thinking_start_token"), settings.get("thinking_end_token")
    opened = not structured and prompt_has_open_thinking(prompt, settings.get("enable_thinking"),
                                                         start, end)
    reasoning, content = ((None, text) if structured else
                          split_thinking(text, start, end, opened, processor=tokenizer))
    if module is None:
        return reasoning, content, []
    result = process_tool_calls(text, module, tools)
    if result.calls:
        # the parser's remaining text is the answer -- and a model can put the call inside the
        # thinking block, so the reasoning is split from what is left too
        reasoning, content = split_thinking(result.remaining_text or "", start, end, opened,
                                            processor=tokenizer)
        content = strip_protocol_markers(content, module)
    elif _opens(text, module):
        # a call the run cut short: the markup is not an answer, only the text before it is
        content = _cut(result.remaining_text or "")
    return reasoning, _answer(content, module), result.calls


@dataclass
class StreamFinish:
    """What the end of a stream owes the client: any leftover reasoning/content, the final tool
    calls, the finish reason -- and a warning if the final call parse failed (the calls already
    streamed stand; the caller logs it)."""

    tail: Optional[ChatMessage] = None
    calls: list = field(default_factory=list)
    all_calls: list = field(default_factory=list)
    reason: str = "stop"
    warning: str = ""


class StreamParser:
    """Feeds generated text through the thinking splitter and the tool-call parser, and emits the
    OpenAI deltas. Streaming is stateful by nature; the state is the point of this class, and its
    job is narrow: :meth:`feed` for the next delta, :meth:`finish` for the tail."""

    def __init__(self, tokenizer, tools, prompt: str, kwargs: dict, parser: str = None):
        self.module = parser_for(tokenizer, parser)
        self.tools = tools
        start, end = kwargs.get("thinking_start_token"), kwargs.get("thinking_end_token")
        # a grammar-constrained answer is all answer: the grammar starts at the first token, so
        # there is no thinking block to split off
        self.opened = (not kwargs.get("logits_processors")
                       and prompt_has_open_thinking(prompt, kwargs.get("enable_thinking"),
                                                    start, end))
        # the call parser sees the whole answer, markup and all: a small model can put the call
        # inside the thinking block, and the final parse would find it there too
        self.thinking = make_response_stream_state(tokenizer, self.opened, start, end)
        self.calls = ToolCallDeltaState(self.module, tools) if self.module else None
        self.rewriter = for_parser(self.module, tools)
        markers = ((self.module.tool_call_start, self.module.tool_call_end)
                   if self.module else (None, None))
        self.visible = ToolCallStreamState(*markers)         # strips call spans from the answer
        self.think_visible = ToolCallStreamState(*markers)   # and from the reasoning
        self.held = ""                     # a call the run has not finished writing yet
        self.pending = ""                 # a marker fragment held until it resolves
        self.raw = bool(kwargs.get("raw_response"))   # no parsing: the model's text is the answer

    def feed(self, text: str, last: bool = False) -> Optional[ChatMessage]:
        """One chunk -> the delta it produces, or None when nothing visible changed."""
        if self.raw:
            return delta(content=text) if text else None
        if self.rewriter is not None:
            text = self.rewriter.feed(text, last=last)
        # the call parser sees the text before the hold drops the call span. A call whose arguments
        # change mid-stream (a repeated parameter) raises here; the finish parse still delivers it
        try:
            fragments = self.calls.feed(text) if self.calls else []
        except ValueError:
            fragments = []
        text = self._hold(text, last)
        piece = self.thinking.feed(text, last=last)
        message = delta(content=self.visible.feed(piece.content, last=last),
                        reasoning=self.think_visible.feed(piece.reasoning, last=last),
                        tool_calls=fragments or None)
        return message if message.model_dump(exclude_none=True, exclude={"role"}) else None

    def _hold(self, text: str, last: bool = False) -> str:
        """The chunk's answer text, with the call protocol removed.

        A call is not answer text: the client would see its markup, and a run cut short would leave
        it there for good. Text from an opener is held until the call's end marker arrives, then the
        whole span is dropped -- the same as :func:`parse` does with the whole answer at once. A
        close marker with no open call is residue too, and so is a marker the run never finished.
        """
        if self.module is None:
            return text
        buf, out = self.pending + text, ""
        self.pending = ""
        markers = _openers(self.module) + _closures(self.module)
        while True:
            if self.held:
                # inside a call: the end marker ends it, and the span is dropped
                self.held += buf
                buf = self.held
                end = self.module.tool_call_end
                closed = _match(buf, (end,) if end else _closures(self.module))
                if closed is None:
                    return out            # the call is still being written
                self.held, buf = "", buf[closed[0] + closed[1]:]
                continue
            at = _match(buf, _openers(self.module))
            if at is not None:
                out += buf[:at[0]]
                self.held, buf = buf[at[0]:], ""
                continue            # the close may already be in this chunk
            for marker in _closures(self.module):
                buf = buf.replace(marker, "")
            held = _hold_prefix(buf, markers)
            if not last:
                # hold back a suffix that could still grow into a marker, so a split marker does
                # not leak into the answer as ordinary text
                self.pending = held
            return out + buf[:len(buf) - len(held)]

    def finish(self, answer: str) -> StreamFinish:
        """The end of the stream: flush the state, then final-parse the whole answer the same
        wrapped form the stream saw."""
        if self.raw:
            return StreamFinish(reason="stop")   # every token already streamed as content
        reasoning, content = finish_content_streams(self.thinking, self.visible)
        tail = self.think_visible.feed(reasoning or "", last=True)
        tail_message = None
        if reasoning or content or tail:
            tail_message = delta(content=content, reasoning=(reasoning or "") + (tail or "") or None)

        parsed = (process_tool_calls(wrap(answer, self.module, self.tools),
                                     self.module, self.tools) if self.module else None)
        calls_out = parsed.calls if parsed else []
        reason = "tool_calls" if calls_out else "stop"
        calls, warning = [], ""
        if calls_out:
            try:                # the calls already streamed are not repeated
                calls = self.calls.finish(calls_out) if self.calls else calls_out
            except ValueError as e:
                warning = str(e)
        if self.held or self.pending:
            # text the run left inside a call that never closed. A call: say so. Prose after a call
            # the model did close: it is the answer, and there is nothing to report
            held = self._flush_held()
            if _is_a_call(held):
                warning = f"held call the parser did not close: {held[:120]!r}"
            if held:
                tail_message = delta(content=((tail_message.content or "") + held
                                              if tail_message else held))
                reason = "tool_calls"
        return StreamFinish(tail=tail_message, calls=calls, all_calls=calls_out,
                            reason=reason, warning=warning)

    def _flush_held(self) -> str:
        """The text a call the run cut short left held, with the markers stripped: what the model
        wrote between the call's opener and wherever it stopped."""
        text = self.held + self.pending
        self.held = self.pending = ""
        return _answer(text, self.module) or ""
