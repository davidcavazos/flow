"""What is loaded, what it costs, and what has to go to make room.

The memory limit is the hard number for all loaded models together: a model that cannot fit under
it is refused before anything moves, and one that fits but finds no room evicts least-recently-used
until it does. No HTTP here -- ``flow.server.app`` and ``flow serve --plan`` both use this.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

from flow import log
from flow.engine import Model
from flow.inspect import inspect
from flow.runtime import session
from flow.settings import Settings, mlx_limit
from flow.spec import ModelSpec
from flow.util import human_bytes


def hsize(n) -> str:
    """A byte count, or ``n/a`` when there is no limit to count against."""
    return human_bytes(n) if n is not None else "n/a"


def load_line(name: str, plan, seconds: float, used: int, limit) -> str:
    """One load, as it happened: what was loaded, what it cost, how long it took and what of the
    limit is left -- over the plan's own lines, which say where that memory goes. ``plan`` is None
    when the model was already loaded."""
    head = (log.line("load", f"{name} -- already loaded") if plan is None else
            log.line("load", f"{name} -- {hsize(plan.cost['total'])} in {seconds:.1f}s "
                             f"[{hsize(used)} / {hsize(limit)}]"))
    if plan is None:
        return head
    body = "\n".join("        " + line.removeprefix("plan").strip()
                     for line in plan.explain().splitlines() if not line.startswith("args"))
    return f"{head}\n{body}"


@dataclass
class Entry:
    """One servable model: a name, where it lives, and the settings it runs under."""

    name: str
    path: Path
    settings: Settings


def gc_collect() -> None:
    import gc
    gc.collect()


class Manager:
    """What is loaded, what it costs, and what has to go to make room.

    ``sessions`` is one per model, not per conversation: no harness sends a conversation id, so the
    session is the last conversation's cache. A second conversation interleaved on the same model
    recomputes its gap -- slower, not wrong.
    """

    def __init__(self, entries: dict, limit_bytes):
        self.entries, self.limit = entries, limit_bytes   # {name: Entry}
        self.loaded: dict = {}                            # name -> Model, touched for LRU order
        self.checkpoints: dict = {}                       # name -> the prefix-cache manager
        self.sessions: dict = {}                          # name -> the conversation's cache
        self._specs: dict = {}                            # path -> ModelSpec, inspected once
        # the headroom is global, like the limit: the first entry's setting, over the budget MLX gets
        first = next(iter(entries.values()), None)
        self.headroom_mb = first.settings.memory_limit_headroom_mb if first else 0

    def spec_of(self, entry: Entry) -> ModelSpec:
        """The model's spec, inspected once per path -- ``inspect`` is a header walk, but there is
        no reason to walk it per request."""
        key = str(entry.path)
        if key not in self._specs:
            self._specs[key] = inspect(entry.path)
        return self._specs[key]

    def used(self) -> int:
        """What mlx holds now -- weights, arenas and the caches of everything loaded."""
        return mx.get_active_memory() + mx.get_cache_memory()

    def free(self):
        """What the limit still has room for, in bytes, counted the way the limit is counted;
        None when there is no limit."""
        return self.limit - self.used() if self.limit else None

    def acquire(self, name: str) -> Model:
        """The loaded model, loading it if needed -- and evicting for it if it fits but the room
        is taken. Raises ValueError with the breakdown when it cannot fit at all."""
        entry = self.entries[name]
        if name in self.loaded:
            self.loaded[name]._lru = time.monotonic()
            log.info(load_line(name, None, 0.0, self.used(), self.limit))
            return self.loaded[name]
        started = time.perf_counter()
        plan = self.spec_of(entry).plan(entry.settings)
        if not plan.fits:
            raise ValueError(plan.reason)
        if self.limit:
            mx.set_memory_limit(mlx_limit(self.limit, self.headroom_mb))   # before anything allocates
        room = self.limit - self.used() if self.limit else float("inf")
        self.evict_for(plan.cost["total"], room, name)
        model = plan.load()
        if self.limit:
            # the model sized its own budget; the server's limit is what MLX enforces for all of
            # them together, so it goes back after the load moved it
            mx.set_memory_limit(mlx_limit(self.limit, self.headroom_mb))
        model.name = name                        # the run reports the entry's name, not the file
        if model.apc is not None:
            model.apc.flow_name = name
        log.info(load_line(name, plan, time.perf_counter() - started, self.used(), self.limit))
        model._lru = time.monotonic()
        self.loaded[name] = model
        self.checkpoints[name] = model.apc          # the manager engine.load made
        # and the conversation it caches: its own cache, and this many of its boundaries
        self.sessions[name] = session.Session(entry.settings.checkpoints)
        return model

    def evict(self, name: str) -> None:
        """Drop a model: its checkpoints go first, then the references, then mlx's arenas."""
        model = self.loaded.pop(name, None)
        self.sessions.pop(name, None)
        manager = self.checkpoints.pop(name, None)
        if manager is not None:
            manager.clear()
        for store in (model.stores.values() if model else ()):
            store.close()
        gc_collect()
        mx.clear_cache()
        log.info(log.line("evict", f"{name} [{hsize(self.used())} / {hsize(self.limit)}]"))

    def evict_for(self, need: int, room: float, keep: str) -> None:
        while room < need:
            victims = sorted((n for n in self.loaded if n != keep), key=lambda n: self.loaded[n]._lru)
            if not victims:
                break
            self.evict(victims[0])
            room = (self.limit or float("inf")) - self.used()