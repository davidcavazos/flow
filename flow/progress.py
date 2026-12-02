"""Progress: the prefill bar and the decode line, both on stderr.

Prefill has known bounds -- the prompt -- so it gets a bar; decode does not, so it gets a line that
counts up and ends with the reason it stopped. mlx-vlm owns the prefill loop and drives its own
tqdm, so the bar is that tqdm with flow's format, installed here.

One generation runs at a time, so the run state the bar reads (the context size, what the prefix
cache already had) is a module global rather than an argument.

Both lines end with the same field: context usage as ``pct used/size``, in thousands of tokens.
"""

import sys

from tqdm.std import tqdm as _tqdm

from .util import human_seconds, say

WIDTH = 78                        # the whole line, so the bar has room to be a bar
FORMAT = "{l_bar}{bar}| {n_fmt}/{total_fmt} {avg} {took} eta {eta} ctx {ctx}"

# the run the bar belongs to: name, context size, tokens the prefix cache already had
run = {"name": "", "ctx": 0, "prefix": 0}


def start(name: str, ctx_size: int, batch_size: int) -> None:
    """Say what is running, and what it will fill. Prefill updates in chunks of ``batch_size``."""
    install()
    run.update(name=name, ctx=int(ctx_size or 0), prefix=0, batch=int(batch_size or 0))


def note_prefix(tokens: int) -> None:
    """What the prefix cache found, so context usage counts it as used."""
    run["prefix"] = int(tokens)


def install() -> None:
    """Put flow's bar under mlx-vlm's tqdm, which is what its prefill loop drives."""
    from mlx_vlm.generate import ar        # ``mlx_vlm.generate`` is a function, not the package
    if getattr(ar.tqdm, "_flow_bar", False):
        return
    Bar._flow_bar = True
    ar.tqdm = Bar


def context(used: int) -> str:
    """``pct used/size`` in thousands of tokens -- the same field on both lines."""
    size = run["ctx"]
    if not size:
        return "-"
    return f"{100 * used // size}% {used // 1000}k/{size // 1000}k"


def tok_s(rate: float) -> str:
    return f"{rate:,.0f} tok/s" if rate else "-"


class Bar(_tqdm):
    """mlx-vlm's prefill bar: progress, average tok/s, total time, ETA, context usage."""

    def __init__(self, *args, **kw):
        kw.update(desc="pre", bar_format=FORMAT, ncols=WIDTH, unit="tok",
                  unit_scale=True, unit_divisor=1000)
        # a pipe gets one line per update and no blank line at the end; a terminal keeps the bar
        kw["leave"] = getattr(kw.get("file") or sys.stderr, "isatty", lambda: False)()
        super().__init__(*args, **kw)

    def display(self, msg=None, pos=None):
        """A pipe cannot take a redraw, so there every update gets its own line."""
        if getattr(self.fp, "isatty", lambda: True)():
            return super().display(msg, pos)
        line = self.__str__() if msg is None else msg
        if line != getattr(self, "shown", None):      # tqdm repaints; a pipe wants one line each
            self.shown = line
            say(line)

    @property
    def format_dict(self):
        d = dict(super().format_dict)
        n, total, took = d["n"], d["total"] or 0, d["elapsed"]
        rate = n / took if took else 0                # average over the whole prefill so far
        d["avg"], d["took"] = tok_s(rate), human_seconds(took)
        d["eta"] = human_seconds((total - n) / rate) if rate and total >= n else "-"
        d["ctx"] = context(run["prefix"] + n)
        return d


def decode(tokens: int, seconds: float, reason: str = "") -> None:
    """The running total, on its own line: tokens, average tok/s, total time, context usage."""
    rate = (tokens - 1) / seconds if seconds and tokens > 1 else 0
    line = (f"dec  {run['name']} {tokens} tok {tok_s(rate)} {human_seconds(seconds)} "
            f"ctx {context(run['prefix'] + tokens)}")
    say(line + (f" {reason}" if reason else ""))
