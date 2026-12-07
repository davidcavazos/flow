"""Progress: the prefill bar, and the decode count as an info line.

Prefill has known bounds -- the prompt -- so it gets a bar; mlx-vlm owns the prefill loop and
drives its own tqdm, so the bar is that tqdm with flow's format, installed here, and it writes to
stderr itself. Decode has no bounds, so ``decode()`` reports the numbers through the log, at info.

One generation runs at a time, so the run state the bar reads (the context size, what the prefix
cache already had) is a module global rather than an argument.
"""

import sys
import time

from tqdm.std import tqdm as _tqdm

from . import log
from .util import ctx, human_seconds, parts, say, tok_s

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


class Bar(_tqdm):
    """mlx-vlm's prefill bar: progress, average tok/s, total time, ETA, context usage."""

    def __init__(self, *args, **kw):
        kw.update(
            desc="prefill",
            bar_format="{l_bar}{bar}| {eta} | {avg}",
            ncols=60,
            unit="tok",
            unit_scale=True,
            unit_divisor=1000,
        )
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
        n = d["n"]
        total = d["total"] or 0
        took = d["elapsed"]
        rate = n / took if took else 0                # average over the whole prefill so far
        d["avg"] = tok_s(rate)
        d["eta"] = human_seconds((total - n) / rate) if rate and total >= n else "-"
        return d


def decode(tokens: int, seconds: float, reason: str = "") -> None:
    """The running decode count, as an info line -- gated by the level, like everything else."""
    if not log.enabled("info"):
        return
    rate = (tokens - 1) / seconds if seconds and tokens > 1 else 0
    fields = parts(f"{tokens} tok", tok_s(rate), human_seconds(seconds),
                   "ctx " + ctx(run["prefix"] + tokens, run["ctx"]), reason)
    log.info(log.line("dec", f"{run['name']} -- {fields}"))


class Counter:
    """The running decode count, as ``dec`` events: every ``batch_size`` tokens, and once at the
    end with the run's finish reason. ``on_text``, if given, sees every chunk first -- the CLI
    prints it, the server queues it. The engine itself reports nothing; this is the caller's view
    of the same cadence the old in-engine reporting had."""

    def __init__(self, batch: int, on_text=None):
        self.batch, self.n, self.start = int(batch or 0), 0, time.perf_counter()
        self.on_text = on_text

    def feed(self, text: str, last: bool = False) -> None:
        if self.on_text:
            self.on_text(text, last)
        self.n += 1
        if self.batch and self.n % self.batch == 0:
            decode(self.n, time.perf_counter() - self.start)

    def finish(self, metrics) -> None:
        reason = "stopped" if metrics.stopped else metrics.finish_reason or "end"
        decode(metrics.tokens, metrics.prefill_seconds + metrics.decode_seconds, reason)
