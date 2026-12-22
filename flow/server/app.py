"""The server: an OpenAI-compatible endpoint over the same inspect -> plan -> load -> generate
path as ``flow run``.

This module is the :class:`App` and its routes -- where the side effects live: the worker thread,
the events, the SSE stream. The logic is in the modules it calls, each doing one focused job the
App just orchestrates:

- :mod:`flow.server.chat`    -- request messages and knobs -> prompt and generate kwargs (pure)
- :mod:`flow.server.parse`   -- the model's markup -> OpenAI structure (pure; ``StreamParser``)
- :mod:`flow.server.wire`    -- data -> OpenAI schemas and SSE events (pure)
- :mod:`flow.server.manager` -- what is loaded, what it costs, LRU eviction
- :mod:`flow.server.mlx`     -- the one place mlx-vlm's server-internal surface is touched

Models load on demand and are dropped least-recently-used when a new one needs the room; the memory
limit is the hard number for all loaded models together. One generation runs at a time (mlx has one
device), on a single worker thread, so models never run side by side.
"""

import asyncio
import hashlib
import re
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from flow import log, progress
from flow.runtime import checkpoints
from flow.tokenizer import count
from flow.util import indented

from . import chat, parse, tools, wire
from .manager import Manager, gc_collect
from .mlx import ChatChoice, ChatRequest, ChatResponse, ModelInfo, ModelsResponse

WORKERS = ThreadPoolExecutor(max_workers=1)      # one at a time, and never in the event loop

# where a tool call the parser could not read is saved, for the parser to read again
ERRORS = Path.home() / ".flow" / "errors" / "tool_calls"

# the markup a call is written in: an answer carrying it and no call is a shape left to read
CALL = re.compile(r"<(?:function|invoke|tool_call)\b|</?tool_call>")


class App:
    def __init__(self, models: dict, limit_bytes):
        self.m = Manager(models, limit_bytes)
        self.api = FastAPI()
        self.api.add_exception_handler(RequestValidationError, bad_request)

        @self.api.get("/v1/models")
        def models_route():
            return ModelsResponse(object="list", data=[
                ModelInfo(id=n, object="model", created=0, loaded=n in self.m.loaded)
                for n in self.m.entries]).model_dump()

        @self.api.post("/v1/chat/completions")
        async def completions(request: ChatRequest):
            name = request.model
            if name not in self.m.entries:
                return wire.error(404, f"unknown model {name!r}; this server serves "
                                       + ", ".join(self.m.entries))
            try:
                model = await asyncio.get_running_loop().run_in_executor(WORKERS,
                                                                       self.m.acquire, name)
            except (ValueError, FileNotFoundError) as e:
                return wire.error(400, str(e))
            except Exception as e:
                return failure(name, e)       # a load that raised is the server's fault, not the client's
            settings = self.m.entries[name].settings
            request_id = f"flow-{int(time.time() * 1000)}"
            log.debug(log.line("debug", f"messages -- "
                        f"{[m.model_dump() for m in request.messages]}"))
            if not request.stream:
                return await self.one(request_id, name, model, settings, request)
            return StreamingResponse(self.stream(request_id, name, model, settings, request),
                                     media_type="text/event-stream")

    # -- the request's view of the model ------------------------------------------

    def tokenizer_of(self, request):
        return self.m.loaded[request.model].tokenizer

    @staticmethod
    def parser_of(request):
        """The tool parser this request asks for, or None to infer one from the template."""
        return getattr(request, "tool_parser", None)

    def generate_of(self, request, settings) -> dict:
        """What reaches generate for this request: its own knobs, the grammar its ``response_format``
        asks for, and whether to return the model's raw text unparsed."""
        return {**chat.gen_kwargs(request),
                **chat.structured(self.tokenizer_of(request), request, settings),
                "raw_response": getattr(settings, "raw_response", False)}

    def checkpoints_of(self, request, settings, prompt, cancel=None) -> dict:
        """This request's view of the model's prefix cache: the turn boundaries it builds on -- the
        only ones the disk tier keeps, the rest stay in memory -- and its cancel flag."""
        manager = self.m.checkpoints.get(request.model)
        if manager is None:
            return {}
        run = checkpoints.view_for(manager, self.tokenizer_of(request), prompt,
                                   settings.to_dict(),
                                   session=self.m.sessions[request.model], cancel=cancel)
        return {"apc_manager": run}

    def notice(self, request, name: str, prompt: str) -> int:
        """One line when a request lands: which model, and how many tokens it brings."""
        tokens = count(self.tokenizer_of(request), prompt)
        log.info(log.line("req", f"{name} -- {tokens} tok in"))
        return tokens

    def fit_context(self, model, kwargs: dict, tokens: int) -> Optional[str]:
        """Why a prompt cannot be served, or None -- and ``kwargs`` clamped to the room left. The
        context the model was planned with is a hard limit, so a prompt over it is refused before the
        run starts, and an answer that would grow the KV past it is cut down to what fits."""
        limit = int((model.args or {}).get("max_kv_size") or 0)
        if not limit:
            return None
        if tokens > limit:
            return f"{tokens} tokens in, over the {limit}-token context this model runs with"
        room = max(1, limit - tokens)
        asked = int(kwargs.get("max_tokens") or room)
        if asked > room:
            kwargs["max_tokens"] = room
            log.info(log.line("ctx", f"{asked} tokens asked for, cut to the {room} the "
                                     f"context has left"))
        return None

    def debug(self, request, name: str, prompt: str, kwargs: dict) -> None:
        """What actually reaches generate -- shown at debug level."""
        manager = kwargs.get("apc_manager")
        bounds = sorted(getattr(manager, "flow_keep", ()) or ()) if manager else []
        log.debug(log.line("debug", "generate -- " + str({
            "prompt_chars": len(prompt),
            "tools": [(t.get("function") or {}).get("name") for t in request.tools or []],
            "parser": tools.infer_tool_parser(self.tokenizer_of(request).chat_template,
                                              self.parser_of(request)) or "-",
            "checkpoints": "on" if manager else "off", "bounds": bounds,
            "knobs": {k: v for k, v in sorted(kwargs.items()) if k != "apc_manager"}})))

    # -- the two response paths ----------------------------------------------------

    async def one(self, request_id, name, model, settings, request):
        """The non-streaming path: one answer, parsed into structure, in one response."""
        try:
            prompt = chat.prompt_of_request(self.tokenizer_of(request), request, settings)
            kwargs = {**self.generate_of(request, settings),
                      **self.checkpoints_of(request, settings, prompt)}
        except ValueError as e:            # a request that cannot be served: the client's fault
            return wire.error(400, str(e))
        tokens = self.notice(request, name, prompt)
        if (why := self.fit_context(model, kwargs, tokens)):
            return wire.error(400, why)
        self.debug(request, name, prompt, kwargs)
        choices, ran = [], []
        for index in range(choices_of(request)):
            try:
                answer, metrics = await self.run(model, prompt, settings,
                                                 seeded(kwargs, settings, index), name=name)
            except Exception as e:
                return failure(name, e)
            reasoning, content, calls = parse.parse(answer, model.tokenizer, request.tools, prompt,
                                                    settings.to_dict(),
                                                    structured=bool(kwargs.get("logits_processors")),
                                                    parser=self.parser_of(request))
            log_request(request, name, metrics, calls, answer)
            if (request.tools and not calls and not kwargs.get("raw_response")
                    and CALL.search(answer or "")):
                capture(name, model, request, answer, "no tool calls parsed")
            choices.append(ChatChoice(
                index=index,
                message=wire.delta(content=content or None, reasoning=reasoning or None,
                                   tool_calls=calls or None),
                finish_reason=finish_of(metrics, calls)))
            ran.append(metrics)
        return JSONResponse(ChatResponse(
            id=request_id, created=int(time.time()), model=name, choices=choices,
            usage=wire.usage_of(ran)).model_dump())

    async def stream(self, request_id, name, model, settings, request):
        """The streaming path: deltas as they arrive -- the answer, the reasoning and the calls each
        in their own field, so what a client keeps is structure and not the model's markup.

        A client that hangs up (an aborted request closes the connection) closes this generator --
        the run is told to stop and says so on its way out."""
        cancel = threading.Event()          # set when the client hangs up
        try:
            prompt = chat.prompt_of_request(self.tokenizer_of(request), request, settings)
            kwargs = {**self.generate_of(request, settings),
                      **self.checkpoints_of(request, settings, prompt, cancel.is_set)}
        except ValueError as e:
            yield wire.error_event(str(e))
            return
        tokens = self.notice(request, name, prompt)
        if (why := self.fit_context(model, kwargs, tokens)):
            yield wire.error_event(why)
            return
        self.debug(request, name, prompt, kwargs)
        created = int(time.time())
        loop, queue, ran = asyncio.get_running_loop(), asyncio.Queue(), []

        def on_token(text, last):
            loop.call_soon_threadsafe(queue.put_nowait, (text, last))

        async def drive(kwargs):
            try:
                answer, metrics = await loop.run_in_executor(
                    WORKERS, self._generate, model, prompt, settings, kwargs, on_token, name,
                    cancel.is_set)
                return answer, metrics, None
            except Exception as e:            # the client gets an error event, not a closed socket
                report(name, e)
                return None, None, e
            finally:
                # through the loop's own queue, not directly: a token the worker thread scheduled
                # ahead of this must be read before the sentinel, or the last one is lost
                loop.call_soon_threadsafe(queue.put_nowait, None)

        chunk = lambda index, message, finish=None: wire.sse(
            wire.chunk(request_id, created, name, message, finish, index))
        for index in range(choices_of(request)):
            kwargs = seeded(kwargs, settings, index)
            parser = parse.StreamParser(model.tokenizer, request.tools, prompt, kwargs,
                                        parser=self.parser_of(request))
            yield chunk(index, wire.delta())
            task = asyncio.create_task(drive(kwargs))
            try:
                while (item := await queue.get()) is not None:
                    text, last = item
                    message = parser.feed(text, last=last)
                    if message is not None:
                        yield chunk(index, message)
            except (asyncio.CancelledError, GeneratorExit):
                cancel.set()    # the run stops at its next token or chunk, and says what it has
                log.info(log.line("cancel", f"{name} -- the client hung up"))
                raise

            answer, metrics, error = await task
            if error is not None:
                yield wire.error_event(f"generation failed: {error}")
                return
            ran.append(metrics)
            finish = parser.finish(answer)
            reason = finish_of(metrics, finish.calls)
            if finish.warning:
                log.warning(log.line("warn", f"{name} -- tool call parse failed, "
                                             f"what was sent stands ({finish.warning})"))
                capture(name, model, request, answer, finish.warning)
            if finish.tail is not None:
                yield chunk(index, finish.tail)
            if finish.calls:
                yield chunk(index, wire.delta(tool_calls=finish.calls))
            log_request(request, name, metrics, finish.all_calls, answer)
            yield chunk(index, wire.delta(), reason)   # the one chunk that closes this choice
        if request.stream_options and request.stream_options.include_usage:
            yield wire.sse(wire.usage_chunk(request_id, created, name, wire.usage_of(ran)))
        yield wire.DONE

    # -- the run, on the worker thread ---------------------------------------------

    async def run(self, model, prompt, settings, kwargs, on_token=None, name="", cancel=None):
        return await asyncio.get_running_loop().run_in_executor(
            WORKERS, self._generate, model, prompt, settings, kwargs, on_token, name, cancel)

    @staticmethod
    def _generate(model, prompt, settings, kwargs, on_token, name, cancel):
        """One generation: the bar and the decode count start, the run goes through the model's own
        generate, and the finish line is reported like the run's."""
        progress.start(name or model.spec.path.stem, model.args.get("max_kv_size"),
                       model.args.get("prefill_step_size"))
        counter = progress.Counter(on_text=on_token)
        run = kwargs.get("apc_manager")
        answer, metrics = model.generate(prompt, on_token=counter.feed, cancel=cancel,
                                         session=None if run is None else run.session, **kwargs)
        counter.finish(metrics)
        return answer, metrics


# -- the side effects: the request line, and giving a failed run's memory back -------------

def log_request(request, name: str, metrics, calls: list, answer: str = "") -> None:
    """What the debug level shows about a request: the raw answer and the previous turn's
    history. The prefill and decode summaries print at their phase boundaries; the tool calls
    are the only thing left to report here."""
    if answer:
        log.debug(log.line("debug", f"answer -- {answer}"))
        log.debug(log.line("debug", "history -- " + str([
            (m.role, sorted(k for k, v in m.model_dump().items() if k != "role" and v))
            for m in request.messages])))
    if metrics.cancelled:
        log.info(log.line("cancel", name))
    if calls:
        log.info(log.line("calls", f"{name} -- {len(calls)} tool calls"))


def capture(name: str, model, request, text: str, why: str) -> None:
    """A tool call the parser could not read, saved whole: the facts that produced it, then the
    model's text. The text is the answer the parser feeds on, so the file parses again on its own
    -- no model, no server -- and the directory is the list of shapes left to support. The file is
    named for the text, so the same failure is saved once."""
    if not (text or "").strip():
        return
    path = ERRORS / (hashlib.sha256(text.encode()).hexdigest() + ".log")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = "\n".join(f"{k}: {v}" for k, v in facts(name, model, request, why))
        path.write_text(f"{header}\n\n{text}")
        log.info(log.line("save", f"{name} -- tool call saved to {path}"))
    except OSError as e:
        log.warning(log.line("warn", f"{name} -- the tool call was not saved: {e}"))


def facts(name: str, model, request, why: str) -> list:
    """What produced this text: the model, when, the knobs that shape the answer, and the tools."""
    out = [("model", name), ("path", str(model.spec.path)),
           ("datetime", datetime.now().isoformat(timespec="seconds")), ("failure", why)]
    for key in ("temperature", "top_p", "top_k", "min_p", "seed", "max_tokens",
                "tool_parser", "tool_choice", "enable_thinking"):
        value = getattr(request, key, None)
        if value is not None:
            out.append((key, str(value)))
    out.append(("tools", ", ".join((t.get("function") or {}).get("name", "")
                                    for t in request.tools or [])))
    return out


async def bad_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    """A request that does not parse: the OpenAI error object, not FastAPI's own shape."""
    first = (exc.errors() or [{}])[0]
    where = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    return wire.error(400, str(first.get("msg", "invalid request"))
                      + (f" at {where}" if where else ""))


def choices_of(request) -> int:
    """How many answers the request asked for. One run per choice: mlx has one device, so they run
    in sequence -- continuous batching would run them together, which is out of scope."""
    return max(1, int(getattr(request, "n", 1) or 1))


def seeded(kwargs: dict, settings, index: int) -> dict:
    """This choice's arguments: each choice gets its own seed, so n choices are n samples and not
    one answer repeated."""
    seed = getattr(settings, "seed", None)
    return {**kwargs, "seed": seed + index} if seed is not None else kwargs


def finish_of(metrics, calls: list) -> str:
    """The choice's finish reason: a call, or what stopped the run -- a run cut short by
    ``max_tokens`` says so, it does not pass for a finished answer."""
    if calls:
        return "tool_calls"
    return "length" if metrics.finish_reason == "length" else "stop"


def failure(name: str, e: Exception) -> JSONResponse:
    """A generation that raised: the detail goes to the log, a 5xx to the client."""
    report(name, e)
    return wire.error(500, f"generation failed: {e}")


def report(name: str, e: Exception) -> None:
    """Say what raised, on both paths -- a stream has no response left to carry the detail -- and
    give back the memory the failed run leaves behind."""
    log.error(log.line("error", f"{name} -- {type(e).__name__}: {e}")
              + "\n" + indented(traceback.format_exc()))
    gc_collect()
    mx.clear_cache()


def app_for(models: dict, limit_bytes) -> FastAPI:
    return App(models, limit_bytes).api