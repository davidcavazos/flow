#!/usr/bin/env python3
"""``pi-run.py MODEL [PROMPTS..] [SERVER_ARGS..]`` -- the flow server, driven by the pi agent.

Starts ``flow serve``, sends each prompt through pi as the next turn of one conversation (the
agent's loop runs to the end of each prompt before the next one starts), then stops the server.

Server output -> this script's stdout. Pi output -> this script's stderr, in light gray.

Arguments before the first flag are the model and the prompts; every flag is passed to
``flow serve``. Pi runs with ``--no-session``, so nothing is written to disk.

    tools/pi-run.py qwen3.5-0.8b "What is this?" "And what does it stream?"
    tools/pi-run.py qwen3.8-flash-next --memory-limit-gb 16 --port 8001
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

GRAY = "\033[90m" if sys.stderr.isatty() else ""
RESET = "\033[0m" if GRAY else ""
DEFAULT_PORT = 8001           # pi's flow-dev provider (~/.pi/agent/models.json)
DEFAULT_PROMPT = "Say one short sentence."
WIDTH = 300                   # rendered field width
READY_SECONDS = 120


def split(argv: list) -> tuple:
    """``(model_and_prompts, server_args)`` -- the first flag starts the server's arguments."""
    for i, arg in enumerate(argv):
        if arg.startswith("-"):
            return argv[:i], argv[i:]
    return argv, []


def port_of(args: list, default: int) -> int:
    """The port the server was told to use, or this script's default -- which it then sets itself."""
    for i, arg in enumerate(args):
        if arg == "--port":
            return int(args[i + 1])
        if arg.startswith("--port="):
            return int(arg.split("=", 1)[1])
    return default


def provider_for(model: str, port: int, path: str = "~/.pi/agent/models.json") -> str | None:
    """The pi provider that points at this port and lists this model."""
    with open(os.path.expanduser(path)) as f:
        providers = json.load(f).get("providers", {})

    def score(item):
        name, provider = item
        url = urllib.parse.urlparse(provider.get("baseUrl", ""))
        ids = [m.get("id") for m in provider.get("models", [])]
        return (model in ids, url.port == port)

    best = max(providers.items(), key=score, default=(None, None))
    return best[0] if any(score(best)) else None


def wait_ready(port: int) -> bool:
    """Poll /v1/models -- it answers as soon as the server is up; models load on first request."""
    deadline = time.time() + READY_SECONDS
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    return False


def run_pi(model: str, prompts: list) -> int:
    """One pi process, every prompt, in order: each prompt is the next turn of the session."""
    cmd = [shutil.which("pi"), "--mode", "json", "--no-session", "--model", model, "--", *prompts]
    pi = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    for line in pi.stdout:
        line = render(line.strip())
        if line is not None:
            print(f"{GRAY}{line}{RESET}", file=sys.stderr, flush=True)
    return pi.wait()


def render(line: str):
    """One JSONL event as one readable line; pi's own diagnostics pass through. None drops it."""
    if not line:
        return None
    if not line.startswith("{"):
        return line
    try:
        event = json.loads(line)
    except ValueError:
        return line
    kind = event.get("type")
    if kind == "session":
        return f"session {event.get('id')}"
    if kind == "message_end":
        return message_line(event.get("message", {}))
    if kind == "tool_execution_end":
        result = event.get("result") or {}
        text = " ".join(b.get("text", "") for b in result.get("content", [])
                        if isinstance(b, dict) and b.get("type") == "text")
        status = "error" if event.get("isError") else "ok"
        return f"  tool {event.get('toolName')} {status} " \
               f"{(event.get('durationMs') or 0) / 1000:.2f}s {clip(text)}"
    return None


def message_line(message: dict) -> str:
    role = {"user": ">", "assistant": "<", "toolResult": "!"}.get(message.get("role", ""),
                                                                  message.get("role", "?"))
    content = message.get("content")
    blocks = [content] if isinstance(content, str) else list(content or [])
    parts = []
    for block in blocks:
        if isinstance(block, str):
            block = {"type": "text", "text": block}
        kind = block.get("type")
        if kind == "text":
            parts.append(clip(block.get("text", "")))
        elif kind == "thinking":
            parts.append("[think] " + clip(block.get("thinking", "")))
        elif kind == "toolCall":
            parts.append(f"[call {block.get('name')}] {clip(json.dumps(block.get('arguments', {})))}")
    usage = message.get("usage") or {}
    if usage:
        parts.append(f"[{usage.get('input', 0)} in, {usage.get('cacheRead', 0)} cached, "
                     f"{usage.get('output', 0)} out]")
    if message.get("stopReason"):
        parts.append(f"[{message['stopReason']}]")
    return f"{role} " + " ".join(p for p in parts if p)


def clip(text) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= WIDTH else text[:WIDTH] + "..."


def stop(server) -> None:
    if server.poll() is not None:
        return
    server.terminate()
    try:
        server.wait(15)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def main(argv: list) -> int:
    positional, server_args = split(argv)
    if not positional:
        return print(__doc__.strip().splitlines()[0], file=sys.stderr) or 2
    model, prompts = positional[0], positional[1:] or [DEFAULT_PROMPT]
    port = port_of(server_args, DEFAULT_PORT)
    if port == DEFAULT_PORT:
        server_args += ["--port", str(port)]      # flow's own default sits on the other provider
    provider = provider_for(model, port)
    if provider is None:
        return print(f"pi-run: no pi provider lists model {model} on port {port}",
                     file=sys.stderr) or 2

    # the server keeps this script's stdout; pi's output is relayed to stderr
    # the server's stdout and stderr both belong to this script's stdout
    server = subprocess.Popen([sys.executable, "-u", "-m", "flow.cli", "serve", model,
                               *server_args], stderr=subprocess.STDOUT)
    try:
        if not wait_ready(port):
            print(f"pi-run: the server did not answer :{port}/v1/models", file=sys.stderr)
            return 1
        print(f"{GRAY}pi-run: {len(prompts)} prompt(s) through {provider}/{model}{RESET}",
              file=sys.stderr, flush=True)
        return run_pi(f"{provider}/{model}", prompts)
    finally:
        stop(server)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
