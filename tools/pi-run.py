#!/usr/bin/env python3
"""``pi-run.py MODEL [PROMPTS..] [SERVER_ARGS..]`` -- the flow server, driven by the pi agent.

Starts ``flow serve``, sends each prompt through pi as the next turn of one conversation (the
agent's loop runs to the end of each prompt before the next one starts), then stops the server.

Server output -> this script's stdout. Pi output -> this script's stderr, in light gray.

Arguments before the first flag are the model and the prompts; every flag is passed to
``flow serve`` except ``--cancel``, which is this script's own. Pi runs with ``--no-session``, so
nothing is written to disk.

    tools/pi-run.py my-model "What is this?" "And what does it stream?"
    tools/pi-run.py my-model --memory-limit-gb 16 --port 8001
    tools/pi-run.py my-model --cancel 3       # hang up on the request 3 seconds in
"""

import json
import os
import shutil
import socket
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


def take_cancel(args: list) -> tuple:
    """``(seconds, rest)`` -- pi-run's own flag, pulled out of the server's arguments."""
    rest, seconds, i = [], None, 0
    while i < len(args):
        arg = args[i]
        if arg == "--cancel":
            seconds, i = float(args[i + 1]), i + 2
        elif arg.startswith("--cancel="):
            seconds, i = float(arg.split("=", 1)[1]), i + 1
        else:
            rest.append(arg)
            i += 1
    return seconds, rest


def cancel_after(port: int, model: str, prompt: str, seconds: float) -> int:
    """One streaming request, hung up on after ``seconds`` -- what pi's ESC does to the connection,
    and what the server should notice. The socket is read by hand because a client read blocks until
    the server sends something, and a run that is prefilling sends nothing. The server's own line
    about the hang-up comes through on stdout."""
    body = json.dumps({"model": model, "stream": True,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    sock = socket.create_connection(("127.0.0.1", port), timeout=0.2)
    sock.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                 f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                 + body)
    start, got = time.time(), 0
    while time.time() < start + seconds:
        try:
            data = sock.recv(4096)
        except TimeoutError:
            continue                # nothing to read yet -- the run is prefilling
        if not data:
            return print(f"pi-run: the server answered all {got} B -- nothing to cancel",
                         file=sys.stderr) or 1
        got += len(data)
    sock.close()
    print(f"{GRAY}pi-run: hung up after {seconds:.1f}s ({got} B in){RESET}", file=sys.stderr,
          flush=True)
    time.sleep(3)                   # give the server a moment to say what it did
    return 0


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
        for out in render(line.strip()):
            print(f"{GRAY}{out}{RESET}", file=sys.stderr, flush=True)
    return pi.wait()


def render(line: str) -> list:
    """One JSONL event as its readable lines; pi's own diagnostics pass through. [] drops it."""
    if not line:
        return []
    if not line.startswith("{"):
        return [line]
    try:
        event = json.loads(line)
    except ValueError:
        return [line]
    kind = event.get("type")
    if kind == "session":
        return [f"session {event.get('id')}"]
    if kind == "message_end":
        return message_line(event.get("message", {}))
    if kind == "tool_execution_end":
        result = event.get("result") or {}
        text = " ".join(b.get("text", "") for b in result.get("content", [])
                        if isinstance(b, dict) and b.get("type") == "text")
        status = "error" if event.get("isError") else "ok"
        return [f"  tool {event.get('toolName')} {status} "
                f"{(event.get('durationMs') or 0) / 1000:.2f}s {clip(text)}"]
    return []


def message_line(message: dict) -> list:
    """One message as its blocks, each on its own line: >>> for the user's prompt, ✏️ response,
    💭 thinking, 🔧 tool call; a tool result keeps its !. Usage and the stop reason get their
    own line."""
    role, content = message.get("role", "?"), message.get("content")
    blocks = [content] if isinstance(content, str) else list(content or [])
    if role in ("user", "toolResult"):
        text = " ".join(str(b if isinstance(b, str) else b.get("text", "")).strip()
                        for b in blocks)
        return [f"{'>>>' if role == 'user' else '!'} {clip(text)}"]
    lines = []
    for block in blocks:
        if isinstance(block, str):
            if block.strip():
                lines.append(f"✏️ {clip(block)}")
        elif block.get("type") == "text" and block.get("text", "").strip():
            lines.append(f"✏️ {clip(block['text'])}")
        elif block.get("type") == "thinking" and block.get("thinking", "").strip():
            lines.append(f"💭 {clip(block['thinking'])}")
        elif block.get("type") == "toolCall":
            lines.append(f"🔧 {block.get('name', '?')} "
                         f"{clip(json.dumps(block.get('arguments', {})))}")
    extra = []
    usage = message.get("usage") or {}
    if usage:
        extra.append(f"[{usage.get('input', 0)} in, {usage.get('cacheRead', 0)} cached, "
                     f"{usage.get('output', 0)} out]")
    if message.get("stopReason"):
        extra.append(f"[{message['stopReason']}]")
    if extra:
        lines.append(" ".join(extra))
    return lines


def clip(text) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= WIDTH else text[:WIDTH] + "..."


def interpreter() -> str:
    """The project's .venv has flow and its deps; the shebang's python may not."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    venv = os.path.join(root, ".venv", "bin", "python")
    return venv if os.path.exists(venv) else sys.executable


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
    seconds, server_args = take_cancel(server_args)
    model, prompts = positional[0], positional[1:] or [DEFAULT_PROMPT]
    port = port_of(server_args, DEFAULT_PORT)
    if port == DEFAULT_PORT:
        server_args += ["--port", str(port)]      # flow's own default sits on the other provider
    provider = provider_for(model, port)
    if provider is None and seconds is None:
        return print(f"pi-run: no pi provider lists model {model} on port {port}",
                     file=sys.stderr) or 2

    # the server keeps this script's stdout; pi's output is relayed to stderr
    # the server's stdout and stderr both belong to this script's stdout
    server = subprocess.Popen([interpreter(), "-u", "-m", "flow.cli", "serve", model,
                               *server_args], stderr=subprocess.STDOUT)
    try:
        if not wait_ready(port):
            print(f"pi-run: the server did not answer :{port}/v1/models", file=sys.stderr)
            return 1
        if seconds is not None:
            return cancel_after(port, model, prompts[0], seconds)
        print(f"{GRAY}pi-run: {len(prompts)} prompt(s) through {provider}/{model}{RESET}",
              file=sys.stderr, flush=True)
        return run_pi(f"{provider}/{model}", prompts)
    finally:
        stop(server)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
