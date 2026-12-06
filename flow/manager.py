"""What is loaded, what it costs, and what has to go to make room.

The memory limit is the hard number for all loaded models together: a model that cannot fit under
it is refused before anything moves, and one that fits but finds no room evicts least-recently-used
until it does. No HTTP here -- ``flow.serve`` and ``flow serve --plan`` both use this.
"""

import time

import mlx.core as mx

from . import checkpoints, events, stream
from .inspect import inspect as inspect_model
from .load import load
from .util import human_bytes


def gc_collect() -> None:
    import gc
    gc.collect()


class Manager:
    """What is loaded, what it costs, and what has to go to make room."""

    def __init__(self, models: dict, limit_bytes: int | None):
        self.models, self.limit = models, limit_bytes       # {name: settings}
        self.loaded: dict[str, object] = {}                  # name -> Model, in least-recently-used order
        self.checkpoints: dict[str, object] = {}             # name -> the prefix-cache manager
        self.mx_limit_set = False

    def cost(self, spec, settings: dict) -> dict:
        """What loading this model would add -- :func:`flow.stream.cost`, the one definition."""
        return stream.cost(spec, settings)

    def used(self) -> int:
        """What mlx holds now -- weights, arenas and the caches of everything loaded."""
        return mx.get_active_memory() + mx.get_cache_memory()

    def free(self):
        """What the limit still has room for, in bytes, counted the way the limit is counted;
        None when there is no limit."""
        return self.limit - self.used() if self.limit else None

    def acquire(self, name: str) -> object:
        """The loaded model, loading it if needed -- and evicting for it if it fits but the room
        is taken. Raises ValueError with the breakdown when it cannot fit at all."""
        settings = self.models[name]
        if name in self.loaded:
            self.loaded[name]._lru = time.monotonic()
            events.emit("load", name=name, cost=None, free=self.free(), already=True)
            return self.loaded[name]
        spec = inspect_model(settings["model_path"])
        if not spec.supported:
            raise ValueError(f"{name} is not supported: " + "; ".join(spec.gaps))
        cost, used = self.cost(spec, settings), self.used()
        if not self.limit:
            room = float("inf")
        else:
            if not self.mx_limit_set:
                mx.set_memory_limit(self.limit)               # before anything allocates
                self.mx_limit_set = True
            room = self.limit - used
        if cost["total"] > (self.limit or float("inf")):
            breakdown = " + ".join(f"{k} {human_bytes(v)}" for k, v in cost.items()
                                   if k != "total")
            raise ValueError(f"{name} cannot fit: {breakdown} = {human_bytes(cost['total'])} "
                             f"against a {human_bytes(self.limit)} limit -- nothing was evicted")
        self.evict_for(cost["total"], room, name)
        model = load(spec, settings)
        events.emit("load", name=name, cost=cost, free=self.free())
        model._lru = time.monotonic()
        self.loaded[name] = model
        self.checkpoints[name] = checkpoints.manager_for(settings, model, name)
        return model

    def evict(self, name: str, for_: str) -> None:
        """Drop a model: its checkpoints go first, then the references, then mlx's arenas."""
        before = self.used()
        self.loaded.pop(name, None)
        manager = self.checkpoints.pop(name, None)
        if manager is not None:
            manager.clear()
        gc_collect()
        mx.clear_cache()
        freed = before - self.used()
        events.emit("evict", name=name, for_=for_, freed=freed, free=self.free())

    def evict_for(self, need: int, room: int, keep: str) -> None:
        while room < need:
            victims = sorted((n for n in self.loaded if n != keep), key=lambda n: self.loaded[n]._lru)
            if not victims:
                break
            self.evict(victims[0], keep)
            room = (self.limit or float("inf")) - self.used()

    def settings_for(self, name: str) -> dict:
        return self.models[name]