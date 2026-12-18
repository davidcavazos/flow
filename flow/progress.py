"""Progress: the prefill bar, and the decode count as an info line.

Prefill has known bounds -- the prompt -- so it gets a bar; mlx-vlm owns the prefill loop and
drives its own tqdm, so the bar is that tqdm with flow's format, installed here, and it writes to
stderr itself. Decode has no bounds, so ``decode()`` reports the numbers: a line rewritten in place
on a terminal, one line per update through a pipe.

One generation runs at a time, so the run state the bar reads (the context size, what the prefix
cache already had) is a module global rather than an argument.
"""

import sys
import time

from tqdm.std import tqdm as _tqdm

from . import log
from .util import brief, human_seconds, say, tok_s

# the run the bar belongs to: name, context size, what the request brought and what the cache
# served, and the tokens the prefix cache already had
run = {"name": "", "ctx": 0, "prefix": 0, "request": 0, "cached": 0, "lookup": None,
       "announced": False, "top": 0.0, "top_prefill": 0.0}

# the last prefill batch's boundary, for the per-batch rate: (tokens done, wall clock)
_batch = None

# the decode line is rewritten in place on a terminal: width of what is currently shown, so the
# next update can pad over the tail of a longer one. Zero means no decode line is on screen.
_shown = 0


def start(name: str, context_size: int, batch_size: int) -> None:
    """Say what is running, and what it will fill. Prefill updates in chunks of ``batch_size``."""
    global _shown
    _shown = 0
    install()
    global _batch
    _batch = None
    run.update(name=name, ctx=int(context_size or 0), prefix=0, request=0, cached=0,
               lookup=None, announced=False, batch=int(batch_size or 0), top=0.0,
               top_prefill=0.0)


def note_prefix(tokens: int) -> None:
    """What the prefix cache found, so context usage counts it as used."""
    run["prefix"] = int(tokens)


def note_request(tokens: int) -> None:
    """What the request brought, in tokens."""
    run["request"] = int(tokens)


def note_lookup(tokens: int, seconds: float) -> None:
    """What the cache lookup found, and what it cost."""
    run["cached"], run["lookup"] = int(tokens), seconds


def announce_prefill(total) -> None:
    """The prefill section's one header: what is left to prefill, what the cache served and what
    it cost to find, and how many batches the rest takes."""
    if run["announced"] or not log.enabled("info"):
        return
    run["announced"] = True
    to_prefill = total or run["request"] - run["cached"]
    batch = run.get("batch") or 0
    batches = -(-to_prefill // batch) if batch else 0
    fields = f"{run['name']} -- {to_prefill} tokens, {run['cached']} cached"
    if run["lookup"] is not None:
        fields += f" in {brief(run['lookup'])}"
    fields += f", {batches} batch{'' if batches == 1 else 'es'}"
    say(log.line("prefill", fields))


def clear_bar() -> None:
    """Erase the prefill bar's line off the screen -- the summary takes its place."""
    fp = sys.stderr
    if getattr(fp, "isatty", lambda: False)():
        fp.write("\r\x1b[K")
        fp.flush()


def install() -> None:
    """Put flow's bar under mlx-vlm's tqdm, which is what its prefill loop drives."""
    from mlx_vlm.generate import ar        # ``mlx_vlm.generate`` is a function, not the package
    if getattr(ar.tqdm, "_flow_bar", False):
        return
    Bar._flow_bar = True
    ar.tqdm = Bar
    # tqdm's default write lock is a multiprocessing lock, which is never closed and so leaks a
    # semaphore at shutdown; one generation runs at a time, so a threading lock is enough
    import threading
    if not hasattr(_tqdm, "_lock"):
        _tqdm.set_lock(threading.RLock())


class Bar(_tqdm):
    """mlx-vlm's prefill bar: progress, average tok/s, total time, ETA, context usage."""

    def update(self, n=1, *a, **kw):
        """One prefill batch done. The per-batch rate is the ceiling the average is held against: the
        average carries the first batch's compile warmup and the trailing short batch, neither of
        which is what the model sustains."""
        global _batch
        out = super().update(n, *a, **kw)
        now = time.perf_counter()
        if _batch is not None:
            tokens, took = self.n - _batch[0], now - _batch[1]
            if tokens > 0 and took > 0:
                run["top_prefill"] = max(run["top_prefill"], tokens / took)
        _batch = (self.n, now)
        return out

    def __init__(self, *args, **kw):
        global _batch
        _batch = (0, time.perf_counter())     # so the first batch has a boundary to measure against
        announce_prefill(kw.get("total"))
        kw.update(
            desc="",
            bar_format="        {bar}| {eta} | {avg}",   # indented under the prefill line
            ncols=60,
            unit="tok",
            unit_scale=True,
            unit_divisor=1000,
        )
        # the bar never stays behind: its last frame is erased when the summary takes its place
        kw["leave"] = False
        super().__init__(*args, **kw)

    def display(self, msg=None, pos=None):
        """A pipe cannot take a redraw, so there every update gets its own line."""
        if getattr(self.fp, "isatty", lambda: True)():
            return super().display(msg, pos)
        if msg is None and not self.n:
            return                                  # the opening frame is noise through a pipe
        line = self.__str__() if msg is None else msg
        if not line or line == getattr(self, "shown", None):
            return                                  # tqdm repaints; a pipe wants one line each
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


def decode(tokens: int, seconds: float, top: float = 0.0, final: bool = False) -> None:
    """The running decode count, in the shape the summary keeps. On a terminal it rewrites one
    line in place, so the per-second updates do not clutter the screen; through a pipe, and the
    final line, each is its own line."""
    if not log.enabled("info"):
        return
    rate = (tokens - 1) / seconds if seconds and tokens > 1 else 0
    fields = (f"avg {rate:.1f} tok/s, top {top:.1f} tok/s, "
              f"{tokens - 1} tokens in {human_seconds(seconds)}")
    text = log.line("decode", f"{run['name']} -- {fields}")
    global _shown
    fp = sys.stderr
    if not getattr(fp, "isatty", lambda: False)():     # a pipe gets one line per update
        log.info(text)
        return
    fp.write("\r" + log.wrap(text + " " * max(0, _shown - len(text))))
    fp.flush()
    _shown = len(text)
    if final:                                          # end the line for whatever comes next
        fp.write("\n")
        fp.flush()
        _shown = 0


class Counter:
    """The running decode count: about one line per second while decoding, and the summary at the
    end. ``on_text``, if given, sees every chunk first -- the CLI prints it, the server queues it.
    ``report=False`` stays silent while decoding (the CLI shows the answer live); the summary
    still prints at the end."""

    every_seconds = 1.0

    def __init__(self, on_text=None, report: bool = True):
        self.n, self.start, self.last = 0, None, None
        self.on_text, self.report = on_text, report

    def feed(self, text: str, last: bool = False) -> None:
        if self.on_text:
            self.on_text(text, last)
        self.n += 1
        now = time.perf_counter()
        if self.start is None:          # the clock starts at the first decoded token, not prefill
            self.start = self.last = now
        elif self.report and now - self.last >= self.every_seconds:
            self.last = now
            decode(self.n, now - self.start, run["top"])

    def finish(self, metrics) -> None:
        """The decode summary: the final count line, the caches that served decode, and the tail."""
        from . import engine
        decode(metrics.tokens, metrics.decode_seconds, metrics.top_rate, final=True)
        tokens = max(metrics.tokens - 1, 0)
        if metrics.decode_compiles:
            # a shape compiled during decode is one the prefill did not teach the kernel: each is a
            # recompile, and the count says how much of the turn went to building graphs
            log.info(f"        {metrics.decode_compiles} compiles during decode"
                     + (f", {metrics.decode_compiles / max(tokens, 1):.1f} per token"
                        if tokens else ""))
        for line in engine.cache_lines(metrics.decode_stores, metrics.decode_seconds, tokens):
            log.info(line)
        if (line := engine.bottleneck(metrics.decode_stores, metrics.decode_seconds)):
            log.info("        " + line)
        log.info(metrics.tail())
