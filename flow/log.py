"""Logging: the engine's one side effect, gated by a level.

Printing is harmless -- it never affects what a run computes -- so the engine, the runtime and the
server may report directly, through the four level functions here. How much is shown is one setting:
``logging_level`` in ``~/.flow/config.toml`` or ``--logging-level`` on the command line, resolved
like any other setting. Nothing is printed below the level, and ``none`` prints nothing at all.

The levels, quietest first::

    none      silent
    error     what went wrong
    warning   what deviated (a refusal, a fallback)
    info      what is happening (the default): loads, requests, the decode count
    debug     the detail: cache hits, disk writes, the raw messages and answers

``line(tag, text)`` is the aligned form the CLI shows -- ``tag`` padded, then ``text``::

    log.info(line("loaded", f"{n} tensors, {k} kquant modules"))
"""

import sys

from .util import GRAY, RESET

# quietest first; the value is the threshold a message must reach to be shown
LEVELS = {"none": -1, "error": 0, "warning": 1, "info": 2, "debug": 3}

_level = LEVELS["info"]
_gray = False                     # gray mode: every line wrapped, so stdout stays normal


def set_gray(gray: bool) -> None:
    """Wrap every emitted line in gray, and end it with a reset -- the terminal's color state is
    shared between stdout and stderr, so only a per-line reset keeps the answer on stdout normal."""
    global _gray
    _gray = bool(gray)


def wrap(text: str) -> str:
    return f"{GRAY}{text}{RESET}" if _gray else text


def set_level(level) -> None:
    """Set how much is shown: a level name (``"info"``) or a number. An unknown name is a typo."""
    global _level
    _level = level if isinstance(level, int) else LEVELS[str(level).lower()]


def get_level() -> str:
    """The current level's name."""
    return next(name for name, value in LEVELS.items() if value == _level)


def enabled(level: str) -> bool:
    """Whether messages at ``level`` would be shown -- for gating work that is only worth doing
    to report (a progress bar, a formatted detail)."""
    return _level >= LEVELS[level]


def _emit(level: str, text: str) -> None:
    if _level >= LEVELS[level]:
        print(wrap(text), file=sys.stderr, flush=True)


def error(text: str) -> None:
    """What went wrong."""
    _emit("error", text)


def warning(text: str) -> None:
    """What deviated."""
    _emit("warning", text)


def info(text: str) -> None:
    """What is happening."""
    _emit("info", text)


def debug(text: str) -> None:
    """The detail."""
    _emit("debug", text)


def line(tag: str, text: str = "") -> str:
    """The aligned log line: ``tag`` padded to a column, then the text."""
    return f"{tag:<7} {text}".rstrip()