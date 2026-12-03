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
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from mlx_vlm.server.request_normalization import (
    _build_gen_args as gen_args_for,
    _chat_message_to_prompt as to_prompt,
    _normalize_instruction_messages as fold_instructions)
from mlx_vlm.server.responses_state import (
    ThinkingStreamState, ToolCallStreamState, finish_content_streams,
    make_response_stream_state, prompt_has_open_thinking, strip_protocol_markers)
from mlx_vlm.server.responses_state import _split_thinking as split_thinking
from mlx_vlm.server.schemas import (ChatChoice, ChatMessage, ChatRequest, ChatResponse,
                                    ChatStreamChoice, ChatStreamChunk, ModelInfo, ModelsResponse,
                                    OpenAIErrorObject, PromptTokensDetails, UsageStats)
from mlx_vlm.tools.extractor import process_tool_calls
from mlx_vlm.tools.registry import _infer_tool_parser as parser_name, load_tool_module
from mlx_vlm.tools.streaming import ToolCallDeltaState

from . import checkpoints, generate
from .formats.gguf.load import budgets as budgets_for
from .inspect import inspect as inspect_model
from .load import load
from .store import floor_slots, plan
from .tokenizer import count
from .util import human_bytes, say

WORKERS = ThreadPoolExecutor(max_workers=1)      # one at a time, and never in the event loop


class Manager:
    """What is loaded, what it costs, and what has to go to make room."""

    def __init__(self, models: dict, limit_bytes: int | None):
        self.models, self.limit = models, limit_bytes       # {name: settings}
        self.loaded: dict[str, object] = {}                  # name -> Model, in least-recently-used order
        self.checkpoints: dict[str, object] = {}             # name -> the prefix-cache manager
        self.mx_limit_set = False

    def cost(self, name: str, spec, settings: dict) -> dict:
        """What loading this model would add: weights, the store's arenas, the KV at this model's
        context size and cache width. All of it config-derived -- nothing has to load to answer."""
        refs = {n: spec.tensors[n] for n in spec.streamed}
        floor = floor_slots(int(spec.summary()["experts_per_token"] or 1),
                            int(settings.get("min_slots", 16)))
        arenas = sum(slots * per for slots, per in plan(refs, budgets_for(spec, settings),
                                                        floor).values())
        dtype = spec.kv_dtype(settings.get("kv_bits"))
        kv = spec.kv_bytes_per_token(dtype, dtype) * int(settings.get("ctx_size", 0)) \
            + spec.kv_state_bytes()
        return {"weights": spec.resident_bytes, "arenas": arenas, "kv": kv,
                "total": spec.resident_bytes + arenas + kv}

    def used(self) -> int:
        """What mlx holds now -- weights, arenas and the caches of everything loaded."""
        return mx.get_active_memory() + mx.get_cache_memory()

    def free(self) -> str:
        """What the limit still has room for, counted the way the limit is counted."""
        return human_bytes(self.limit - self.used()) if self.limit else "n/a"

    def acquire(self, name: str) -> object:
        """The loaded model, loading it if needed -- and evicting for it if it fits but the room
        is taken. Raises ValueError with the breakdown when it cannot fit at all."""
        settings = self.models[name]
        if name in self.loaded:
            self.loaded[name]._lru = time.monotonic()
            say(f"load   {name} -- already loaded, free {self.free()}")
            return self.loaded[name]
        spec = inspect_model(settings["model_path"])
        if not spec.supported:
            raise ValueError(f"{name} is not supported: " + "; ".join(spec.gaps))
        cost, used = self.cost(name, spec, settings), self.used()
        if not self.limit:
            room = float("inf")
        else:
            if not self.mx_limit_set:
                mx.set_memory_limit(self.limit)               # before anything allocates
                self.mx_limit_set = True
            room = self.limit - used
        if cost["total"] > (self.limit or float("inf")):
            breakdown = " + ".join(f"{k} {human_bytes(v)}" for k, v in cost.items()
                                   if k != "total")
            raise ValueError(f"{name} cannot fit: {breakdown} = {human_bytes(cost['total'])} "
                             f"against a {human_bytes(self.limit)} limit -- nothing was evicted")
        self.evict_for(cost["total"], room, name)
        model = load(spec, settings)
        say(f"load   {name} -- {human_bytes(cost['total'])}, free {self.free()}")
        say("       " + " + ".join(f"{k} {human_bytes(cost[k])}"
                                  for k in ("weights", "arenas", "kv")))
        model._lru = time.monotonic()
        self.loaded[name] = model
        self.checkpoints[name] = checkpoints.manager_for(settings, model, name)
        return model

    def evict(self, name: str, for_: str) -> None:
        """Drop a model: its checkpoints go first, then the references, then mlx's arenas."""
        before = self.used()
        self.loaded.pop(name, None)
        manager = self.checkpoints.pop(name, None)
        if manager is not None:
            manager.clear()
        gc_collect()
        mx.clear_cache()
        freed = before - self.used()
        say(f"evict  {name} for {for_} -- freed {human_bytes(freed)}, free {self.free()}")

    def evict_for(self, need: int, room: int, keep: str) -> None:
        while room < need:
            victims = sorted((n for n in self.loaded if n != keep), key=lambda n: self.loaded[n]._lru)
            if not victims:
                break
            self.evict(victims[0], keep)
            room = (self.limit or float("inf")) - self.used()

    def settings_for(self, name: str) -> dict:
        return self.models[name]


def gc_collect() -> None:
    import gc
    gc.collect()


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
    reasoning, content = split_thinking(text, settings.get("thinking_start_token"),
                                        settings.get("thinking_end_token"),
                                        prompt_has_open_thinking(
                                            prompt, settings.get("enable_thinking"),
                                            settings.get("thinking_start_token"),
                                            settings.get("thinking_end_token")),
                                        processor=tok)
    module = parser_for(tok)
    if module is None:
        return reasoning, content, []
    result = process_tool_calls(text, module, tools)
    if result.calls:
        # the parser's remaining text is the answer; the splitter has already seen the whole answer
        _, content = split_thinking(result.remaining_text or "", processor=tok)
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
            if os.environ.get("FLOW_DEBUG"):
                print("messages:" + json.dumps([m.model_dump() for m in request.messages])[:400],
                      file=sys.stderr)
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
        """One line when a request lands: which model, and how many tokens it brings."""
        say(f"req    {name} {count(self.tokenizer_of(request), prompt)} tok in")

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
        """Under FLOW_DEBUG: what actually reaches generate -- the prompt, the client's knobs, the
        tool parser and the checkpoints this request builds on."""
        if not os.environ.get("FLOW_DEBUG"):
            return
        manager = kwargs.get("apc_manager")
        knobs = {k: v for k, v in sorted(kwargs.items()) if k != "apc_manager"}
        bounds = sorted(getattr(manager, "flow_keep", ()) or ()) if manager else []
        print(f"generate {name} -- {len(prompt)} chars, {len(request.tools or [])} tools, "
              f"parser {parser_name(self.tokenizer_of(request)) or '-'}, checkpoints "
              f"{'on' if manager else 'off'} {bounds}, "
              + json.dumps(knobs, default=str, sort_keys=True)[:300], file=sys.stderr)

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
        # the call parser needs the markup the splitter strips, so it gets its own view
        thinking, view = make_response_stream_state(tok, opened, start, end), \
            ThinkingStreamState(opened, start, end)
        calls = ToolCallDeltaState(module, tools) if module else None
        visible = ToolCallStreamState(module.tool_call_start if module else None,
                                      module.tool_call_end if module else None)

        def delta(*, content=None, reasoning=None, tool_calls=None):
            return ChatMessage(role="assistant", content=content, reasoning_content=reasoning,
                               tool_calls=tool_calls)

        yield sse(chunk(delta()))
        task = asyncio.create_task(drive())
        try:
            while (item := await queue.get()) is not None:
                text, last = item
                piece = thinking.feed(text, last=last)
                fragments = calls.feed(view.feed(text, last=last).content) if calls else []
                message = delta(content=visible.feed(piece.content, last=last),
                                reasoning=piece.reasoning, tool_calls=fragments or None)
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
        if reasoning or content:
            yield sse(chunk(delta(content=content, reasoning=reasoning)))
        parsed = process_tool_calls(answer, module, tools) if module else None
        calls_out = parsed.calls if parsed else []
        finish = "tool_calls" if calls_out else "stop"
        if calls_out:
            try:                # the calls already streamed are not repeated
                rest = calls.finish(calls_out) if calls else calls_out
            except ValueError as e:
                print(f"stream {name} -- {e}; what was sent stands", file=sys.stderr)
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
    """One line per request: who, what it cost, what came back, what the cache served. With
    FLOW_DEBUG, the raw answer and what the client sent back for the previous turn."""
    if os.environ.get("FLOW_DEBUG") and answer:
        print("answer:  " + repr(answer)[:220], file=sys.stderr)
        messages = request.messages if isinstance(request, ChatRequest) else request.get("messages", [])
        print("history: " + str([(m.role if hasattr(m, "role") else m.get("role"),
                                  sorted(k for k, v in (m if isinstance(m, dict)
                                                       else m.model_dump()).items()
                                        if k != "role" and v)) for m in messages])[:220],
              file=sys.stderr)
    cached = metrics.get("cached_tokens", 0)
    print(f"request {name} -- {metrics['prompt_tokens']} in ({cached} cached), "
          f"{metrics['tokens']} out, {metrics['decode_tokens_per_second']:.0f} tok/s decode, "
          f"{len(calls)} tool calls", file=sys.stderr)


def failure(name: str, e: Exception) -> JSONResponse:
    """A generation that raised: the detail goes to the log, a 5xx to the client."""
    report(name, e)
    return JSONResponse({"error": error_object(f"generation failed: {e}")}, status_code=500)


def report(name: str, e: Exception) -> None:
    """Say what raised, on both paths -- a stream has no response left to carry the detail -- and
    give back the memory the failed run leaves behind."""
    print(f"request {name} failed -- {type(e).__name__}: {e}", file=sys.stderr)
    traceback.print_exc(file=sys.stderr)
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
