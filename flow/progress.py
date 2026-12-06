"""Progress: the prefill bar, and the decode count as an event.

Prefill has known bounds -- the prompt -- so it gets a bar; mlx-vlm owns the prefill loop and
drives its own tqdm, so the bar is that tqdm with flow's format, installed here, and it writes to
stderr itself. Decode has no bounds, so ``decode()`` just emits the numbers and lets the CLI render
them.

One generation runs at a time, so the run state the bar reads (the context size, what the prefix
cache already had) is a module global rather than an argument.
"""

import sys

from tqdm.std import tqdm as _tqdm

from . import events
from .util import human_seconds, say, tok_s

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
    """The running total, as an event for the CLI to render."""
    events.emit("decode", name=run["name"], tokens=tokens, seconds=seconds, reason=reason,
                used=run["prefix"] + tokens, total=run["ctx"])
