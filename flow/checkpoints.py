"""Checkpoints: mlx-vlm's prefix cache, placed at turn boundaries.

A checkpoint is the cache state at a token boundary, so the next turn that starts from the same
prefix pays for only the new tokens. mlx-vlm takes one every ``checkpoints_interval`` tokens and
one at the end of the prompt; flow asks for the boundaries a prompt already proves it needs -- the
end of every message before the newest one. The first of those is the instruction block, which
every conversation starts with, so its checkpoint is shared across sessions.

Memory keeps every checkpoint. The disk tier is opt-in (0 keeps everything in memory), one namespace
per model -- the exact-cache key is the token prefix alone, so a shared directory mixes models -- and
it gets only what flow asked for: an interval checkpoint is not worth an SSD write. With the cap off,
``checkpoints_system_prompt`` still gets the tier, for the shared checkpoint alone. The settings:
``checkpoints`` (in-memory entries, 0 turns it off), ``checkpoints_interval`` (tokens),
``checkpoints_disk_gb``, ``checkpoints_dir``, ``checkpoints_system_prompt``.
"""

import sys
from pathlib import Path

from mlx_vlm import apc, apc_coordinator as coordinator
from mlx_vlm.models import cache as mcache

from .formats.gguf import models as archs
from .util import human_bytes

MIN_INTERVAL = 2048
ENTRIES = 5


def install_boundaries() -> None:
    """Let flow's boundaries into the coordinator's list.

    It computes its own and the streaming path hands that straight to generate_step, so there is no
    argument left for a caller to use. The manager carries the set for the request now running.
    """
    if getattr(coordinator.APCCoordinator, "_flow_boundaries", False):
        return
    original = coordinator.APCCoordinator.checkpoint_lengths

    def with_flow(self, token_ids, media_token_ids, **kw):
        return sorted(set(original(self, token_ids, media_token_ids, **kw))
                      | set(getattr(self.manager, "flow_keep", ())))

    coordinator.APCCoordinator.checkpoint_lengths = with_flow
    coordinator.APCCoordinator._flow_boundaries = True


def install() -> None:
    """Teach mlx-vlm's memory accounting about a quantized cache, whose state is a list."""
    if getattr(mcache, "_flow_lists_widened", False):
        return
    original = mcache._kv_memory_profile

    def widened(c, token_count):
        if isinstance(getattr(c, "keys", None), list):
            c.keys = tuple(c.keys)
        if isinstance(getattr(c, "values", None), list):
            c.values = tuple(c.values)
        return original(c, token_count)

    mcache._kv_memory_profile = widened
    mcache._flow_lists_widened = True
    # an architecture that imported the profile by name kept its own reference, so the patch has to
    # go on that copy too -- the importer already ran, so the modules loaded so far get rebound
    for module in list(sys.modules.values()):
        if getattr(module, "_kv_memory_profile", None) is original:
            module._kv_memory_profile = widened


def namespace(settings: dict, model) -> str:
    """The disk tier's namespace, one per model, through mlx-vlm's own fingerprint. The exact-cache
    key is the token prefix alone, so without this two models served from one directory read each
    other's checkpoints -- and a checkpoint carries the layout of the model that wrote it."""
    return apc.apc_disk_namespace(str(model.spec.path),
                                  **{key: settings.get(key) for key in
                                     ("kv_bits", "kv_key_bits", "kv_value_bits", "kv_group_size",
                                      "kv_quant_scheme", "quantized_kv_start")})


def manager_for(settings: dict, model, name: str = "") -> object:
    """The manager for one loaded model, or None when checkpoints are off -- including for an
    architecture whose file says the prefix cache cannot serve it."""
    entries = int(settings.get("checkpoints", ENTRIES) or 0)
    if entries <= 0:
        return None
    arch = archs.get(model.spec.arch)
    if arch is not None and not getattr(arch, "CHECKPOINTS", True):
        print(f"checkpoints {name}: off -- {model.spec.arch} cannot use them", file=sys.stderr,
              flush=True)
        return None
    install()
    install_boundaries()
    interval = int(settings.get("checkpoints_interval", MIN_INTERVAL) or 0)
    disk_gb = float(settings.get("checkpoints_disk_gb", 0) or 0)
    shared = bool(settings.get("checkpoints_system_prompt", False))
    manager = apc.from_env(model_namespace=namespace(settings, model), overrides={
        "enabled": True,
        "checkpoint_entries": entries,
        "checkpoint_interval_tokens": interval,
        # the cap turns the tier off, except for the shared checkpoint, which asks for it anyway
        "disk_path": str(Path(str(settings.get("checkpoints_dir", "~/.flow/checkpoints/")))
                         .expanduser()) if disk_gb or shared else None,
        "disk_enabled": bool(disk_gb or shared),
        "disk_max_gb": disk_gb or None,
    })
    apc.self_check_model_apc(model.model, kv_bits=settings.get("kv_bits"), log=False)
    manager.exact_cache_min_tokens = 1        # flow decides which boundaries are worth storing
    manager.flow_keep = set()                 # the boundaries of the request now running
    manager.flow_disk = set()                 # which of them the disk tier keeps
    if disk_gb or shared:                   # the filter decides what the tier is allowed to keep
        manager.disk = DiskFilter(manager.disk, manager)
        report(name, manager)
    return manager


class DiskFilter:
    """The disk tier, but only for the boundaries flow wants kept; the rest stay in memory.

    The manager hands every store to the disk tier when one exists, so the filter sits in front of
    it. Everything else on the tier -- lookups, the write callbacks, the byte counters -- passes
    straight through.
    """

    def __init__(self, disk, manager):
        self.disk, self.manager = disk, manager

    def __getattr__(self, name):
        return getattr(self.disk, name)

    def save_exact_cache(self, cache_hash, token_ids, extra_hash, prompt_cache, **kw):
        if len(token_ids) not in self.manager.flow_disk:
            return False
        return self.disk.save_exact_cache(cache_hash, token_ids, extra_hash, prompt_cache, **kw)


def report(name: str, manager) -> None:
    """Say so when the disk tier finishes a write: how much it added and what the tier holds."""
    before = [manager.disk.disk_bytes]

    def on_write(count: int) -> None:
        manager._record_disk_writes(count)            # the manager's own accounting, kept
        added = manager.disk.disk_bytes - before[0]
        print(f"checkpoint {name}: wrote {count} file(s), {human_bytes(max(0, added))}, "
              f"tier now {human_bytes(manager.disk.disk_bytes)}", file=sys.stderr, flush=True)
        before[0] = manager.disk.disk_bytes

    def on_failure(count: int) -> None:
        manager._record_disk_write_failures(count)
        print(f"checkpoint {name}: write failed ({count})", file=sys.stderr, flush=True)

    manager.disk.set_write_callbacks(on_write, on_failure)


# the marker the template writes at the end of every message, built so this file stays printable
CLOSE = chr(60) + "|im_end|" + chr(62)


def disk_set(bounds: list, settings: dict) -> set:
    """The boundaries the disk tier keeps: all of them under a cap; with the cap off, only the
    shared one (the first) when ``checkpoints_system_prompt`` asked for it."""
    if not float(settings.get("checkpoints_disk_gb", 0) or 0):
        return {bounds[0]} if settings.get("checkpoints_system_prompt") and bounds else set()
    return set(bounds)


def boundaries(tok, prompt: str, settings: dict) -> list:
    """Token positions to checkpoint: the end of every message but the newest. The ids decide --
    one close marker per message, in order -- because the boundary has to be a position in the
    stream the model is fed, and re-encoding a prefix of the text does not always give one."""
    if int(settings.get("checkpoints", ENTRIES) or 0) <= 0:
        return []
    ids = list(tok.encode(prompt, add_special_tokens=False))
    marker, newline = tok.get_vocab().get(CLOSE, tok.eos_token_id), newline_id(tok)
    out = [i + 2 for i, t in enumerate(ids) if t == marker and ids[i + 1:i + 2] == [newline]]
    return out[:-1]                           # the newest turn has nothing after it


def newline_id(tok) -> int:
    """The id of the newline the template writes after every marker."""
    ids = list(tok.encode("\n", add_special_tokens=False))
    return ids[0] if len(ids) == 1 else -1
