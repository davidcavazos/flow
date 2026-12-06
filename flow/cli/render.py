"""The engine's events, rendered for a human -- the only place flow prints engine output.

Every line is ``tag  name -- fields``: the tag says what happened, the fields are the data the
engine emitted (bytes, seconds, rates -- formatted here, never below). Kinds and fields:

    load     name, cost{weights,arenas,kv,total}, free, already
    evict    name, for_, freed, free
    loaded   tensors, kquant, permuted, streamed
    warn     name, message, detail
    req      name, tokens
    cache    name, hit, tokens, seconds, source, path
    chk      name, arch
    disk     name, tokens, size, path   |   name, failed
    decode   name, tokens, seconds, reason, used, ctx
    cancel   name, prompt_tokens, tokens
    request  name, prompt_tokens, cached, tokens, rate, calls, cancelled
    failed   name, error, trace
    debug    topic, data
"""

import os
import sys

from flow import events
from flow.util import human_bytes, human_seconds, tok_s

TAG = 7                                   # every tag is padded to this width


def install() -> None:
    events.on(render)


def render(kind: str, **d) -> None:
    fn = RENDERERS.get(kind)
    text = fn(**d) if fn else None
    for line in filter(None, (text or "").splitlines()):
        print(line, file=sys.stderr, flush=True)


def tag(kind: str) -> str:
    return f"{kind:<{TAG}}"


def parts(*fields) -> str:
    return ", ".join(str(f) for f in fields if f not in (None, "", 0)) or "-"


def hsize(n) -> str:
    return human_bytes(n) if n is not None else "n/a"


def brief(seconds: float) -> str:
    """A lookup's time, in the unit it deserves."""
    return f"{seconds * 1000:.1f}ms" if seconds < 0.2 else human_seconds(seconds)


def ctx(used: int, total: int) -> str:
    """Context usage as ``pct% (used k/total k)``."""
    return "-" if not total else f"{100 * used // total}% ({used // 1000}k/{total // 1000}k)"


def indented(text: str) -> str:
    return "\n".join(" " * TAG + line for line in text.splitlines())


# one function per kind; each returns the full line(s)

def load(name, cost, free, already=False):
    if already:
        return f"{tag('load')} {name} -- already loaded, free {hsize(free)}"
    breakdown = " + ".join(f"{k} {hsize(cost[k])}" for k in ("weights", "arenas", "kv"))
    return f"{tag('load')} {name} -- {hsize(cost['total'])} ({breakdown}), free {hsize(free)}"


def evict(name, for_, freed, free):
    return f"{tag('evict')} {name} for {for_} -- freed {hsize(freed)}, free {hsize(free)}"


def loaded(tensors, kquant, permuted, streamed):
    which = f"streaming {', '.join(streamed)}" if streamed else "nothing streamed"
    return f"{tag('loaded')} {tensors} tensors, {kquant} kquant modules " \
           f"({permuted} permuted), {which}"


def mtp(name, drafter, bytes):
    return f"{tag('mtp')} {name} -- {drafter} drafter, {hsize(bytes)}"


def warn(name, message, detail=None):
    line = f"{tag('warn')} {name} -- {message}"
    return line + (f" ({detail})" if detail else "")


def req(name, tokens):
    return f"{tag('req')} {name} -- {tokens} tok in"


def cache(name, hit, tokens, seconds, source="", path=""):
    if not hit:
        return f"{tag('cache')} {name} -- miss, {brief(seconds)}"
    line = f"{tag('cache')} {name} -- hit {tokens} tok, {brief(seconds)}, {source}"
    return line + (f"\n{indented(path)}" if path else "")


def chk(name, arch):
    return f"{tag('chk')} {name} -- off, {arch} cannot use checkpoints"


def disk(name, tokens=None, size=None, path="", failed=None):
    if failed is not None:
        return f"{tag('disk')} {name} -- write failed ({failed})"
    line = f"{tag('disk')} {name} -- {tokens} tok, {hsize(size)}"
    return line + (f"\n{indented(path)}" if path else "")


def decode(name, tokens, seconds, reason="", used=0, total=0):
    rate = (tokens - 1) / seconds if seconds and tokens > 1 else 0
    fields = (f"{tokens} tok", tok_s(rate), human_seconds(seconds),
              "ctx " + ctx(used, total), reason)
    return f"{tag('dec')} {name} -- {parts(*fields)}"


def cancel(name, prompt_tokens, tokens):
    return f"{tag('cancel')} {name} -- {prompt_tokens} tok in, {tokens} out, client hung up"


def request(name, prompt_tokens, cached, tokens, rate, calls, cancelled=False):
    fields = (f"{prompt_tokens} in ({cached} cached)", f"{tokens} out",
              f"{rate:.0f} tok/s", f"{calls} calls", "cancelled" if cancelled else "")
    return f"{tag('done')} {name} -- {parts(*fields)}"


def failed(name, error, trace=""):
    line = f"{tag('error')} {name} -- {error}"
    return line + (f"\n{indented(trace)}" if trace else "")


def debug(topic, data):
    """Debug events show only under FLOW_DEBUG."""
    if not os.environ.get("FLOW_DEBUG"):
        return None
    return f"{tag('debug')} {topic} -- {str(data)[:400]}"


RENDERERS = {"load": load, "evict": evict, "loaded": loaded, "mtp": mtp, "warn": warn,
             "req": req, "cache": cache, "chk": chk, "disk": disk, "decode": decode,
             "cancel": cancel, "request": request, "failed": failed, "debug": debug}