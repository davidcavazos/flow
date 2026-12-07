"""The server: an OpenAI-compatible endpoint over the same inspect -> load -> generate path as
``flow run``.

Models load on demand and are dropped least-recently-used when a new one needs the room. The
memory limit is the hard number for all loaded models together: a model that cannot fit under it
is refused before anything moves, and one that fits but finds no room evicts until it does.

One generation runs at a time (mlx has one device), and the app runs its work in a single worker
thread, so models never run side by side.

The wire shapes, the request normalization and the answer split come from mlx-vlm -- its request
schema, its tool parser for the model's chat template, its thinking splitter, its prefix-cache
checkpoints (see :mod:`flow.checkpoints`) -- so a client gets structure (reasoning, answer, calls)
instead of the model's markup, and the next turn pays only for its new tokens.
"""

import asyncio
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx

from .manager import Manager, gc_collect
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from mlx_vlm.server.request_normalization import (
    _build_gen_args as gen_args_for,
    _chat_message_to_prompt as to_prompt,
    _normalize_instruction_messages as fold_instructions)
from mlx_vlm.server.responses_state import (
    ToolCallStreamState, finish_content_streams,
    make_response_stream_state, prompt_has_open_thinking, strip_protocol_markers)
from mlx_vlm.server.responses_state import _split_thinking as split_thinking
from mlx_vlm.server.schemas import (ChatChoice, ChatMessage, ChatRequest, ChatResponse,
                                    ChatStreamChoice, ChatStreamChunk, ModelInfo, ModelsResponse,
                                    OpenAIErrorObject, PromptTokensDetails, UsageStats)
from mlx_vlm.tools.extractor import process_tool_calls
from mlx_vlm.tools.registry import _infer_tool_parser as parser_name, load_tool_module
from mlx_vlm.tools.streaming import ToolCallDeltaState

from . import checkpoints, events, generate, stream, toolcalls
from .tokenizer import count

WORKERS = ThreadPoolExecutor(max_workers=1)      # one at a time, and never in the event loop


def normalize(messages: list) -> list:
    """The messages as the chat template expects them: instructions (pi sends its system prompt as
    a ``developer`` turn) folded into the leading system message, tool-call arguments back to dicts
    for the templates that iterate them, and a ``tool_calls`` field on every assistant message --
    the template reads it even on the ones that made no call."""
    out = [to_prompt(m if isinstance(m, dict) else m.model_dump()) for m in messages]
    for m in out:
        if m["role"] == "assistant" and not m.get("tool_calls"):
            m["tool_calls"] = []
    fold_instructions(out, None)
    return out


def kwargs_of(request: ChatRequest) -> dict:
    """The extra fields a client sends alongside the schema -- ``chat_template_kwargs`` reaches
    both the template and the generation arguments."""
    return getattr(request, "chat_template_kwargs", None) or {}


def parser_for(tok):
    """The library's tool parser for this model's chat template, or None if it has no format."""
    name = parser_name(tok.chat_template)
    return load_tool_module(name) if name else None


def parse(text: str, tok, tools, prompt: str, settings: dict) -> tuple:
    """``(reasoning, content, calls)`` -- what the model meant, stated the way OpenAI states it.

    The splitter takes the reasoning (its own field), the parser takes the calls (as data), and what
    is left is the answer. A generation prompt that already opened the thinking block is the normal
    case, so the split is told where the answer starts.
    """
    module = parser_for(tok)
    text = toolcalls.wrap(text, module, tools)      # bare calls take the wrapped form
    start, end = settings.get("thinking_start_token"), settings.get("thinking_end_token")
    opened = prompt_has_open_thinking(prompt, settings.get("enable_thinking"), start, end)
    reasoning, content = split_thinking(text, start, end, opened, processor=tok)
    if module is None:
        return reasoning, content, []
    result = process_tool_calls(text, module, tools)
    if result.calls:
        # the parser's remaining text is the answer -- and a model can put the call inside the
        # thinking block, so the reasoning is split from what is left too
        reasoning, content = split_thinking(result.remaining_text or "", start, end, opened,
                                            processor=tok)
        content = strip_protocol_markers(content, module) or None
    return reasoning, content, result.calls


class App:
    def __init__(self, models: dict, limit_bytes: int | None):
        self.m = Manager(models, limit_bytes)
        self.api = FastAPI()

        @self.api.get("/v1/models")
        def models_route():
            return ModelsResponse(object="list", data=[
                ModelInfo(id=n, object="model", created=0, loaded=n in self.m.loaded)
                for n in self.m.models]).model_dump()

        @self.api.post("/v1/chat/completions")
        async def completions(request: ChatRequest):
            name = request.model
            if name not in self.m.models:
                return error(404, f"unknown model {name!r}; this server serves "
                                  + ", ".join(self.m.models))
            try:
                model = await asyncio.get_event_loop().run_in_executor(WORKERS,
                                                                       self.m.acquire, name)
            except (ValueError, FileNotFoundError) as e:
                return error(400, str(e))
            settings = self.m.settings_for(name)
            request_id = f"flow-{int(time.time() * 1000)}"
            events.emit("debug", topic="messages",
                        data=[m.model_dump() for m in request.messages])
            if not request.stream:
                return await self.one(request_id, name, model, settings, request)
            return StreamingResponse(self.stream(request_id, name, model, settings, request),
                                     media_type="text/event-stream")

    def prompt_of(self, request: ChatRequest, settings: dict) -> str:
        """The rendered prompt: the request's own template settings win over the ones the settings
        file, the command line or the model's default supply."""
        return self.tokenizer_of(request).apply_chat_template(
            normalize(request.messages), tools=request.tools,
            add_generation_prompt=True, tokenize=False,
            **{**generate.template_kwargs(settings), **(kwargs_of(request) or {})})

    def tokenizer_of(self, request: ChatRequest):
        return self.m.loaded[request.model].tokenizer

    def gen_kwargs(self, request: ChatRequest, settings: dict) -> dict:
        """mlx-vlm's own path from a request to generate kwargs, keeping only what the request
        asked for: what it didn't comes from the model's settings, and the library's defaults sit
        under both."""
        args = gen_args_for(request, self.tokenizer_of(request)).to_generate_kwargs()
        out = {key: value for key, value in args.items() if key in request.model_fields_set}
        if "max_tokens" not in out and getattr(request, "max_completion_tokens", None) is not None:
            out["max_tokens"] = request.max_completion_tokens   # pi's spelling of the cap
        out.update(kwargs_of(request) or {})     # pi sends its thinking settings here
        return out

    def checkpoints_of(self, request: ChatRequest, settings: dict, prompt: str,
                       cancel=None) -> dict:
        """This request's view of the model's prefix cache: the turn boundaries it builds on -- the
        only ones the disk tier keeps, the rest stay in memory -- and its cancel flag."""
        manager = self.m.checkpoints.get(request.model)
        if manager is None:
            return {}
        bounds = checkpoints.boundaries(self.tokenizer_of(request), prompt, settings)
        run = checkpoints.Run(manager)      # this request's view: its boundaries and its cancel
        run.flow_keep, run.flow_disk, run.flow_cancel = set(bounds), checkpoints.disk_set(
            bounds, settings), cancel
        return {"apc_manager": run}

    def notice(self, request, name: str, prompt: str) -> None:
        """One event when a request lands: which model, and how many tokens it brings."""
        events.emit("req", name=name, tokens=count(self.tokenizer_of(request), prompt))

    async def one(self, request_id, name, model, settings, request) -> JSONResponse:
        prompt = self.prompt_of(request, settings)
        kwargs = {**self.gen_kwargs(request, settings),
                **self.checkpoints_of(request, settings, prompt)}
        self.notice(request, name, prompt)
        self.debug(request, name, prompt, kwargs)
        try:
            answer, metrics = await self.run(model, prompt, settings, kwargs, name=name)
        except Exception as e:
            return failure(name, e)
        thinking, content, calls = parse(answer, model.tokenizer, request.tools, prompt, settings)
        log(request, name, metrics, calls, answer)
        message = ChatMessage(role="assistant", content=content or None,
                              reasoning_content=thinking or None, tool_calls=calls or None)
        return JSONResponse(ChatResponse(
            id=request_id, created=int(time.time()), model=name,
            choices=[ChatChoice(index=0, message=message,
                                finish_reason="tool_calls" if calls else "stop")],
            usage=usage(metrics)).model_dump())

    def debug(self, request: ChatRequest, name: str, prompt: str, kwargs: dict) -> None:
        """What actually reaches generate -- the prompt, the client's knobs, the tool parser and
        the checkpoints this request builds on. The CLI shows it only under FLOW_DEBUG."""
        manager = kwargs.get("apc_manager")
        bounds = sorted(getattr(manager, "flow_keep", ()) or ()) if manager else []
        events.emit("debug", topic="generate", data={
            "prompt_chars": len(prompt), "tools": len(request.tools or []),
            "parser": parser_name(self.tokenizer_of(request)) or "-",
            "checkpoints": "on" if manager else "off", "bounds": bounds,
            "knobs": {k: v for k, v in sorted(kwargs.items()) if k != "apc_manager"}})

    async def run(self, model, prompt: str, settings: dict, kwargs: dict, on_token=None,
                  name="", cancel=None):
        return await asyncio.get_event_loop().run_in_executor(
            WORKERS, generate.generate, model, prompt, settings, on_token, kwargs, name, cancel)

    async def stream(self, request_id, name, model, settings, request):
        """Deltas as they arrive: the answer, the reasoning and the calls each get their own field,
        so what a client keeps is structure and not the model's markup.

        A client that hangs up (pi's ESC aborts the request) closes this generator -- the run is
        told to stop and says so on its way out."""
        prompt = self.prompt_of(request, settings)
        cancel = threading.Event()          # set when the client hangs up
        kwargs = {**self.gen_kwargs(request, settings),
                  **self.checkpoints_of(request, settings, prompt, cancel.is_set)}
        self.notice(request, name, prompt)
        self.debug(request, name, prompt, kwargs)
        tools, tok, created = request.tools, model.tokenizer, int(time.time())
        loop, queue, failed = asyncio.get_running_loop(), asyncio.Queue(), []

        def on_token(text, last):
            loop.call_soon_threadsafe(queue.put_nowait, (text, last))

        async def drive():
            try:
                answer, metrics = await loop.run_in_executor(
                    WORKERS, generate.generate, model, prompt, settings, on_token, kwargs, name,
                    cancel.is_set)
            except Exception as e:            # the client gets an error event, not a closed socket
                report(name, e)
                failed.append(e)
                answer, metrics = None, {}
            queue.put_nowait(None)            # the reader stops here
            return answer, metrics

        def chunk(delta, finish=None):
            return ChatStreamChunk(id=request_id, created=created, model=name,
                                   choices=[ChatStreamChoice(index=0, delta=delta,
                                                             finish_reason=finish)])

        start, end = kwargs.get("thinking_start_token"), kwargs.get("thinking_end_token")
        opened = prompt_has_open_thinking(prompt, kwargs.get("enable_thinking"), start, end)
        module = parser_for(tok)
        # the call parser sees the whole answer, markup and all: a small model can put the call
        # inside the thinking block, and the final parse would find it there too
        thinking = make_response_stream_state(tok, opened, start, end)
        calls = ToolCallDeltaState(module, tools) if module else None
        rewriter = toolcalls.for_parser(module, tools)
        markers = (module.tool_call_start, module.tool_call_end) if module else (None, None)
        visible = ToolCallStreamState(*markers)         # strips call spans from the answer
        think_visible = ToolCallStreamState(*markers)   # and from the reasoning

        def delta(*, content=None, reasoning=None, tool_calls=None):
            return ChatMessage(role="assistant", content=content, reasoning_content=reasoning,
                               tool_calls=tool_calls)

        yield sse(chunk(delta()))
        task = asyncio.create_task(drive())
        try:
            while (item := await queue.get()) is not None:
                text, last = item
                if rewriter is not None:
                    text = rewriter.feed(text, last=last)
                piece = thinking.feed(text, last=last)
                fragments = calls.feed(text) if calls else []
                message = delta(content=visible.feed(piece.content, last=last),
                                reasoning=think_visible.feed(piece.reasoning, last=last),
                                tool_calls=fragments or None)
                if message.model_dump(exclude_none=True, exclude={"role"}):
                    yield sse(chunk(message))
        except (asyncio.CancelledError, GeneratorExit):
            cancel.set()        # the run stops at its next token or chunk, and says what it has
            raise

        answer, metrics = await task
        if failed:
            event = json.dumps({"error": error_object(f"generation failed: {failed[0]}")})
            yield f"data: {event}\n\n"
            return
        reasoning, content = finish_content_streams(thinking, visible)
        tail = think_visible.feed(reasoning or "", last=True)
        if reasoning or content or tail:
            yield sse(chunk(delta(content=content,
                                  reasoning=(reasoning or "") + (tail or "") or None)))
        # the final parse sees the same wrapped form the stream did
        parsed = process_tool_calls(toolcalls.wrap(answer, module, tools), module, tools) \
            if module else None
        calls_out = parsed.calls if parsed else []
        finish = "tool_calls" if calls_out else "stop"
        if calls_out:
            try:                # the calls already streamed are not repeated
                rest = calls.finish(calls_out) if calls else calls_out
            except ValueError as e:
                events.emit("warn", name=name, message="tool call parse failed, "
                                                       "what was sent stands", detail=str(e))
                rest = []
            if rest:
                yield sse(chunk(delta(tool_calls=rest), finish))
        log(request, name, metrics, calls_out, answer)
        yield sse(chunk(delta(), finish))
        if request.stream_options and request.stream_options.include_usage:
            yield "data: " + ChatStreamChunk(id=request_id, created=created, model=name,
                                             usage=usage(metrics)).model_dump_json() + "\n\n"
        yield "data: [DONE]\n\n"


def log(request, name: str, metrics: dict, calls: list, answer: str = "") -> None:
    """One event per request: who, what it cost, what came back, what the cache served. The CLI
    shows the raw answer and the previous turn's history only under FLOW_DEBUG."""
    if answer:
        events.emit("debug", topic="answer", data=answer)
        events.emit("debug", topic="history", data=[
            (m.role, sorted(k for k, v in m.model_dump().items() if k != "role" and v))
            for m in request.messages])
    events.emit("request", name=name, prompt_tokens=metrics["prompt_tokens"],
                cached=metrics.get("cached_tokens", 0), tokens=metrics["tokens"],
                rate=metrics["decode_tokens_per_second"], calls=len(calls),
                cancelled=metrics.get("cancelled", False))


def failure(name: str, e: Exception) -> JSONResponse:
    """A generation that raised: the detail goes to the log, a 5xx to the client."""
    report(name, e)
    return JSONResponse({"error": error_object(f"generation failed: {e}")}, status_code=500)


def report(name: str, e: Exception) -> None:
    """Say what raised, on both paths -- a stream has no response left to carry the detail -- and
    give back the memory the failed run leaves behind."""
    events.emit("failed", name=name, error=f"{type(e).__name__}: {e}",
                trace=traceback.format_exc())
    gc_collect()
    mx.clear_cache()


def error_object(message: str) -> dict:
    return OpenAIErrorObject(message=message, code="server_error",
                             type="server_error").model_dump()


def usage(metrics: dict) -> UsageStats:
    return UsageStats(prompt_tokens=metrics["prompt_tokens"],
                      completion_tokens=metrics["tokens"],
                      total_tokens=metrics["prompt_tokens"] + metrics["tokens"],
                      prompt_tokens_details=PromptTokensDetails(
                          cached_tokens=metrics.get("cached_tokens", 0)))


def sse(chunk: ChatStreamChunk) -> str:
    return f"data: {chunk.model_dump_json()}\n\n"


def error(status: int, message: str) -> JSONResponse:
    kind = "server_error" if status >= 500 else "invalid_request_error"
    return JSONResponse({"error": OpenAIErrorObject(message=message, code=kind,
                                                    type=kind).model_dump()}, status_code=status)


def app_for(models: dict, limit_bytes: int | None) -> FastAPI:
    return App(models, limit_bytes).api
