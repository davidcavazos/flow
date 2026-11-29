"""The server: an OpenAI-compatible endpoint over the same inspect -> load -> generate path as
``flow run``.

Models load on demand and are dropped least-recently-used when a new one needs the room. The
memory limit is the hard number for all loaded models together: a model that cannot fit under it
is refused before anything moves, and one that fits but finds no room evicts until it does.

One generation runs at a time (mlx has one device), and the app runs its work in a single worker
thread, so models never run side by side.

An answer is split by mlx-vlm's own pieces -- the tool parser its registry picks for the model's
chat template, its thinking splitter, its request normalizer -- so the wire shape carries structure
(reasoning, answer, calls) instead of the model's markup, and a client's history stays clean.
"""

import asyncio
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from mlx_vlm.server.request_normalization import (
    _chat_message_to_prompt as to_prompt,
    _normalize_instruction_messages as fold_instructions)
from mlx_vlm.server.responses_state import (
    ThinkingStreamState, ToolCallStreamState, finish_content_streams,
    make_response_stream_state, prompt_has_open_thinking, strip_protocol_markers)
from mlx_vlm.server.responses_state import _split_thinking as split_thinking
from mlx_vlm.tools.extractor import process_tool_calls
from mlx_vlm.tools.registry import _infer_tool_parser as parser_name, load_tool_module
from mlx_vlm.tools.streaming import ToolCallDeltaState

from . import generate
from .formats.gguf.load import budgets as budgets_for
from .inspect import inspect as inspect_model
from .load import load
from .store import floor_slots, plan
from .util import human_bytes

WORKERS = ThreadPoolExecutor(max_workers=1)      # one at a time, and never in the event loop
THINKING = ("thinking_start_token", "thinking_end_token", "enable_thinking")


class Manager:
    """What is loaded, what it costs, and what has to go to make room."""

    def __init__(self, models: dict, limit_bytes: int | None):
        self.models, self.limit = models, limit_bytes       # {name: settings}
        self.loaded: dict[str, object] = {}                  # name -> Model, in least-recently-used order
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

    def acquire(self, name: str) -> object:
        """The loaded model, loading it if needed -- and evicting for it if it fits but the room
        is taken. Raises ValueError with the breakdown when it cannot fit at all."""
        settings = self.models[name]
        if name in self.loaded:
            self.loaded[name]._lru = time.monotonic()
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
        model._lru = time.monotonic()
        self.loaded[name] = model
        return model

    def evict(self, name: str, for_: str) -> None:
        """Drop a model: mlx's arenas and weights go when the last reference does."""
        self.loaded.pop(name, None)
        gc_collect()
        mx.clear_cache()
        print(f"evict  {name} for {for_} -- {human_bytes(self.used())} in use", file=sys.stderr)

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
    out = [to_prompt(m) for m in messages]
    for m in out:
        if m["role"] == "assistant" and not m.get("tool_calls"):
            m["tool_calls"] = []
    fold_instructions(out, None)
    return out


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
            return {"object": "list",
                    "data": [{"id": n, "object": "model", "owned_by": "flow",
                              "created": 0} for n in self.m.models]}

        @self.api.post("/v1/chat/completions")
        async def completions(request: dict):
            name = request.get("model")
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
            if not request.get("stream"):
                return await self.one(request_id, name, model, settings, request)
            return StreamingResponse(self.stream(request_id, name, model, settings, request),
                                     media_type="text/event-stream")

    def prompt_of(self, request: dict, settings: dict) -> str:
        tok = self.tokenizer_of(request)
        return tok.apply_chat_template(normalize(request.get("messages", [])),
                                       tools=request.get("tools"),
                                       add_generation_prompt=True, tokenize=False,
                                       **(request.get("chat_template_kwargs") or {}))

    def tokenizer_of(self, request: dict):
        return self.m.loaded[request["model"]].tokenizer

    def sampling(self, request: dict, settings: dict) -> dict:
        """The run settings, with what the request asked for on top."""
        out = dict(settings)
        for key, setting in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
                             ("min_p", "min_p"), ("presence_penalty", "presence_penalty"),
                             ("repetition_penalty", "repetition_penalty")):
            if request.get(key) is not None:
                out[setting] = request[key]
        out["max_tokens"] = request.get("max_completion_tokens") or request.get("max_tokens") \
            or settings.get("max_tokens")
        if request.get("seed") is not None:
            out["seed"] = request["seed"]
        for key in THINKING:                              # chat_template_kwargs drive the split
            if (request.get("chat_template_kwargs") or {}).get(key) is not None:
                out[key] = request["chat_template_kwargs"][key]
        return out

    async def one(self, request_id, name, model, settings, request) -> JSONResponse:
        prompt = self.prompt_of(request, settings)
        answer, metrics = await self.run(model, prompt, self.sampling(request, settings))
        thinking, content, calls = parse(answer, model.tokenizer, request.get("tools"),
                                         prompt, settings)
        log(request, name, metrics, calls, answer)
        message = {"role": "assistant", "content": content or None,
                   **({"reasoning_content": thinking} if thinking else {}),
                   **({"tool_calls": calls} if calls else {})}
        return JSONResponse({
            "id": request_id, "object": "chat.completion", "created": int(time.time()),
            "model": name, "choices": [{"index": 0, "message": message,
                                        "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": usage(metrics)})

    async def run(self, model, prompt: str, settings: dict):
        return await asyncio.get_event_loop().run_in_executor(
            WORKERS, generate.generate, model, prompt, settings)

    async def stream(self, request_id, name, model, settings, request):
        """Deltas as they arrive: the answer, the reasoning and the calls each get their own field,
        so what a client keeps is structure and not the model's markup."""
        prompt = self.prompt_of(request, settings)
        settings = self.sampling(request, settings)
        tools, tok, created = request.get("tools"), model.tokenizer, int(time.time())
        loop, queue = asyncio.get_running_loop(), asyncio.Queue()

        def on_token(text, last):
            loop.call_soon_threadsafe(queue.put_nowait, (text, last))

        async def drive():
            result = await loop.run_in_executor(WORKERS, generate.generate,
                                                model, prompt, settings, on_token)
            queue.put_nowait(None)            # the reader stops here
            return result

        def chunk(delta, finish=None):
            return {"id": request_id, "object": "chat.completion.chunk", "created": created,
                    "model": name, "choices": [{"index": 0, "delta": delta,
                                                "finish_reason": finish}]}

        start, end = settings.get("thinking_start_token"), settings.get("thinking_end_token")
        opened = prompt_has_open_thinking(prompt, settings.get("enable_thinking"), start, end)
        module = parser_for(tok)
        # the call parser needs the markup the splitter strips, so it gets its own view
        thinking, view = make_response_stream_state(tok, opened, start, end), \
            ThinkingStreamState(opened, start, end)
        calls = ToolCallDeltaState(module, tools) if module else None
        visible = ToolCallStreamState(module.tool_call_start if module else None,
                                      module.tool_call_end if module else None)

        def delta_of(*, content=None, reasoning=None, tool_calls=None):
            return {k: v for k, v in (("content", content), ("reasoning_content", reasoning),
                                      ("tool_calls", tool_calls)) if v}

        yield sse(chunk({"role": "assistant"}))
        task = asyncio.ensure_future(drive())
        while (item := await queue.get()) is not None:
            text, last = item
            delta = thinking.feed(text, last=last)
            fragments = calls.feed(view.feed(text, last=last).content) if calls else []
            payload = delta_of(content=visible.feed(delta.content, last=last),
                               reasoning=delta.reasoning, tool_calls=fragments or None)
            if payload:
                yield sse(chunk(payload))

        answer, metrics = await task
        reasoning, content = finish_content_streams(thinking, visible)
        if delta_of(content=content, reasoning=reasoning):
            yield sse(chunk(delta_of(content=content, reasoning=reasoning)))
        parsed = process_tool_calls(answer, module, tools) if module else None
        calls_out = parsed.calls if parsed else []
        finish = "tool_calls" if calls_out else "stop"
        if calls_out:
            try:                # the calls already streamed are not repeated
                rest = calls.finish(calls_out) if calls else calls_out
            except ValueError as e:
                print(f"stream {name} -- {e}; what was sent stands", file=sys.stderr)
                rest = []
            yield sse(chunk(delta_of(tool_calls=rest or None), finish))
        log(request, name, metrics, calls_out, answer)
        yield sse(chunk({}, finish))
        if (request.get("stream_options") or {}).get("include_usage"):
            yield "data: " + json.dumps({"id": request_id, "object": "chat.completion.chunk",
                                         "created": created, "model": name, "choices": [],
                                         "usage": usage(metrics)}) + "\n\n"
        yield "data: [DONE]\n\n"


def log(request: dict, name: str, metrics: dict, calls: list, answer: str = "") -> None:
    """One line per request: who, what it cost, what came back. With FLOW_DEBUG, the raw answer and
    what the client sent back for the previous turn."""
    if os.environ.get("FLOW_DEBUG") and answer:
        print("answer:  " + repr(answer)[:220], file=sys.stderr)
        print("history: " + str([(m.get("role"), sorted(k for k in m if k not in ("role", "content")))
                                 for m in request.get("messages", [])])[:220], file=sys.stderr)
    print(f"request {name} -- {metrics['prompt_tokens']} in, {metrics['tokens']} out, "
          f"{metrics['decode_tokens_per_second']:.0f} tok/s decode, "
          f"{len(calls)} tool calls", file=sys.stderr)


def usage(metrics: dict) -> dict:
    return {"prompt_tokens": metrics["prompt_tokens"], "completion_tokens": metrics["tokens"],
            "total_tokens": metrics["prompt_tokens"] + metrics["tokens"]}


def sse(payload) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "flow_error", "param": None}},
                        status_code=status)


def app_for(models: dict, limit_bytes: int | None) -> FastAPI:
    return App(models, limit_bytes).api
