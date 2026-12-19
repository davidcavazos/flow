"""Byte and time formatting, and the host's own memory numbers.

Nothing here knows about models or formats.
"""

import hashlib
import os
import resource
import subprocess
import sys
import time

GRAY, RESET = "\033[90m", "\033[0m"


def brief(seconds: float) -> str:
    """A duration's time, in the unit it deserves."""
    return f"{seconds * 1000:.1f}ms" if seconds < 0.2 else human_seconds(seconds)


def parts(*fields) -> str:
    """The fields that carry something, comma-joined -- a log line's tail."""
    return ", ".join(str(f) for f in fields if f not in (None, "", 0)) or "-"


def indented(text: str, width: int = 8) -> str:
    """Continuation lines, indented under a log line's tag."""
    return "\n".join(" " * width + line for line in text.splitlines())


def sha256(text: str) -> str:
    """The answer's digest -- the caller's to compute, not the engine's: an agentic loop runs many
    turns and most never look at it."""
    return hashlib.sha256(text.encode()).hexdigest()


def human_bytes(n) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if unit == "B" and n < 1000:
            return f"{int(n)} B"
        if n < 1000:
            # round at the target precision first, so 9.999 GB reads as 10.0 GB, not 10.00 GB
            v = round(n, 2 if n < 10 else 1)
            return f"{v:.2f} {unit}" if v < 10 else f"{v:.1f} {unit}"
        n = n / 1000.0
    return f"{n:.1f} PB"


def human_count(n) -> str:
    """A count in the unit it deserves: 652080 -> 652k, 1048576 -> 1.0M."""
    for suffix, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= div:
            v = n / div
            return f"{v:.1f}{suffix}" if v < 10 else f"{v:.0f}{suffix}"
    return str(int(n))


def human_seconds(s) -> str:
    if s < 1:
        return f"{s:.2f}s"
    if s < 60:
        return f"{s:.1f}s"
    m, s = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def tok_s(rate: float) -> str:
    return f"{rate:,.0f} tok/s" if rate else "-"


def power_mode() -> str:
    """The machine's power source -- ``ac`` or ``battery`` on macOS, ``unknown`` elsewhere or when
    it cannot be read. A laptop that drops to low power mode off the charger computes at two
    different ceilings, so this is what tells one run's numbers from another's."""
    if sys.platform != "darwin":
        return "unknown"
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True,
                             timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if "AC Power" in out:
        return "ac"
    if "Battery Power" in out:
        return "battery"
    return "unknown"


def cpu_seconds() -> float:
    """This process's user+system CPU time. A stall that burns CPU is not a stall waiting on the
    disk or the GPU, so the share of a phase's wall time this is the only way to tell them."""
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def peak_rss_bytes() -> int:
    """The process's peak resident size -- bytes on macOS, kilobytes on Linux."""
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return n if sys.platform == "darwin" else n * 1024


def physical_footprint_bytes() -> int | None:
    """macOS's own number for a process -- what Activity Monitor calls Physical Footprint, the one its
    memory-pressure ledger uses. ``rusage_info_v0``, straight from <sys/resource.h>: a uuid, six
    counters, wired, resident, footprint."""
    if sys.platform != "darwin":
        return None
    import ctypes
    import struct
    buf = ctypes.create_string_buffer(256)
    if ctypes.CDLL("libSystem.B.dylib").proc_pid_rusage(os.getpid(), 0, buf) != 0:
        return None
    return struct.unpack_from("<Q", buf, 72)[0]


def say(text) -> None:
    """One line of progress, on stderr -- stdout is the report."""
    from . import log
    print(log.wrap(text), file=sys.stderr, flush=True)


_T0 = time.perf_counter()


def tick(label: str, color: str = GRAY) -> None:
    """Time since the previous tick, on stderr -- one line per phase, so the slow one is named."""
    global _T0
    now = time.perf_counter()
    print(f"{color}{label} in {now - _T0:.2f}s{RESET}", file=sys.stderr, flush=True)
    _T0 = now


def memory_dict() -> dict:
    """The memory ledger as data: mlx's device memory, the process's physical footprint and peak
    RSS."""
    import mlx.core as mx
    return {"active": mx.get_active_memory(), "peak_mlx": mx.get_peak_memory(),
            "footprint": physical_footprint_bytes(), "peak_rss": peak_rss_bytes()}


def memline() -> str:
    """The memory ledger in one line."""
    from . import log
    m = memory_dict()
    foot = m["footprint"]
    return log.line("memory", f"active {human_bytes(m['active'])} | "
                              f"peak {human_bytes(m['peak_mlx'])} MLX | "
                              f"footprint {human_bytes(foot) if foot is not None else '?'} | "
                              f"peak RSS {human_bytes(m['peak_rss'])}")
