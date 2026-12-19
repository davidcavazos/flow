"""Checkpoints: where a conversation's cache is kept, and what survives it.

Two stores, for two different reaches. The conversation's own cache (:mod:`flow.runtime.session`)
is the one the next turn uses: it is already in memory, it costs nothing to keep, and a turn's
prompt extends the last one, so it is reused as it stands. A checkpoint *here* -- mlx-vlm's prefix
cache -- is for what a conversation cannot reach: the instruction block, shared by every
conversation, kept on disk.

Boundaries are the end of every message but the newest: a position the prompt already proves it
needs. ``checkpoints`` is how many of them the session keeps -- each one is the hybrid layers'
recurrent state, constant and the same at any context length. ``checkpoints_disk_gb`` caps the disk
tier and ``checkpoints_system_prompt`` puts the shared checkpoint on it; with the cap off only that
one is written, since an interval checkpoint is not worth an SSD write. One namespace per model --
the exact-cache key is the token prefix alone, so a shared directory mixes models.
"""

import sys
import time
from pathlib import Path

from mlx_vlm import apc, apc_coordinator as coordinator
from mlx_vlm.models import cache as mcache

from flow import log, progress
from flow.settings import Settings
from flow.util import brief, human_bytes, indented
from flow.formats.gguf import models as archs


class Cancelled(Exception):
    """Raised at a checkpoint boundary when the run has been asked to cancel. The batch already
    running finishes; the next one does not start. So the stop is as quick as the boundary plan:
    a prompt with room for a checkpoint every chunk stops at the end of the chunk it was in."""


class Run:
    """This request's view of the model's prefix cache: its boundaries, and its cancel flag.

    The manager belongs to the model and outlives the request, so it cannot hold what differs
    between two of them -- mlx-vlm's coordinator is made per call and reads what it is handed,
    so a request brings its own view and several can run at once. Everything else on the manager
    passes straight through."""

    def __init__(self, manager):
        self.manager = manager
        self.flow_keep, self.flow_disk, self.flow_cancel = set(), set(), None
        self.session = None                 # the conversation's cache, when there is one

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def store_exact_cache(self, token_ids, prompt_cache, **kw):
        """Stamp this request's disk set onto the tier's filter, then store. The filter sits on the
        manager, which outlives the request, so it cannot hold the set itself."""
        disk = self.manager.disk
        if disk is not None:
            disk.flow_disk = self.flow_disk
        if self.session is not None:
            self.session.mark(len(token_ids), prompt_cache)
        return self.manager.store_exact_cache(token_ids, prompt_cache, **kw)


def view_for(manager, tokenizer, prompt: str, settings: dict,
             session=None, cancel=None) -> "Run":
    """One request's view of the manager: the boundaries this prompt proves it needs, the subset the
    disk tier keeps, the conversation's cache and the caller's cancel flag. The server builds one per
    request; a test drives the same path, so the two cannot drift apart."""
    bounds = (boundaries(tokenizer, prompt, settings,
                         getattr(manager, "flow_close", DEFAULT_CLOSE))
              if manager is not None else [])
    run = Run(manager)
    run.flow_keep = set(bounds)
    run.flow_disk = disk_set(bounds, settings)
    run.flow_cancel = cancel
    run.session = session
    return run


def install_hooks() -> None:
    """Every patch flow puts under mlx-vlm's prefix cache and memory accounting -- one entry point,
    each patch guarded so it lands once."""
    install_lookups()
    install_cancel()
    install_memory_profile()
    install_boundaries()


def install_lookups() -> None:
    """Say what the prefix cache found, once per request: a miss, or what it saved and where from.

    The manager's lookups are wrapped to record what each found; the coordinator is the one call
    that knows the answer the request gets, so the line is written here.
    """
    if getattr(coordinator.APCCoordinator, "_flow_lookups", False):
        return
    original = coordinator.APCCoordinator.lookup

    def timed(self, token_ids, **kw):
        self.manager.flow_found = []
        start = time.perf_counter()
        hit = original(self, token_ids, **kw)
        took = time.perf_counter() - start
        progress.note_lookup(int(hit["prefix_len"]) if hit else 0, took)
        name = getattr(self.manager, "flow_name", "?")
        if not hit:
            log.debug(log.line("cache", f"{name} -- miss, {brief(took)}"))
            return hit
        found = max(getattr(self.manager, "flow_found", ()) or (), key=lambda f: f[1],
                    default=None)
        source, path = (found[0], found[3]) if found else ("memory", "")
        text = f"{name} -- hit {hit['prefix_len']} tok, {brief(took)}, {source}"
        log.debug(log.line("cache", text + (f"\n{indented(path)}" if path else "")))
        return hit

    coordinator.APCCoordinator.lookup = timed
    coordinator.APCCoordinator._flow_lookups = True


def record(manager, name: str) -> None:
    """Time the manager's lookups and remember what each found -- memory or a file, and which.
    Say when an in-memory checkpoint is stored and what that eviction pushed out."""
    manager.flow_name = name
    manager.flow_found = []
    manager.flow_path = ""
    original_store = manager.store_exact_cache

    def store(token_ids, prompt_cache, **kw):
        before = len(manager._exact_cache)
        ok = original_store(token_ids, prompt_cache, **kw)
        if ok:
            evicted = max(0, before + 1 - manager._exact_cache_max)
            log.info(log.line("chk", f"{manager.flow_name} -- store {len(token_ids)} tok"
                                     + (f", evict {evicted}" if evicted else "")))
        return ok

    manager.store_exact_cache = store
    for method, source in (("lookup_exact_cache", "memory"), ("lookup_prefix", "memory"),
                           ("lookup_prefix_disk_cache", "file")):
        original = getattr(manager, method)

        def timed(*args, original=original, source=source, **kw):
            start = time.perf_counter()
            out = original(*args, **kw)
            tokens = int(out[1]) if isinstance(out, tuple) and out[1] else 0
            if tokens:
                manager.flow_found.append((source, tokens, time.perf_counter() - start,
                                           path_of(manager, source)))
                progress.note_prefix(tokens)
            return out

        setattr(manager, method, timed)


def path_of(manager, source: str) -> str:
    """The file the last lookup of this kind used -- recorded by the tier's own filter."""
    return getattr(manager, "flow_path", "") if source == "file" else ""


def install_cancel() -> None:
    """Let a cancelled run out at a checkpoint boundary.

    The checkpoint at the boundary is stored first: the prefix it covers is complete, so it is
    worth what it costs, and the run can be picked up from there.
    """
    if getattr(coordinator.APCCoordinator, "_flow_cancel", False):
        return
    original = coordinator.APCCoordinator.store_checkpoint

    def store(self, token_ids, prompt_cache, **kw):
        ok = original(self, token_ids, prompt_cache, **kw)
        # a manager built outside flow's own factory (a baseline, in a test) has no such flag
        cancel = getattr(self.manager, "flow_cancel", None)
        if cancel is not None:
            # the pause hands the GIL over, and the event loop's news that the client hung up lands
            # in this boundary -- without it the worker is inside mlx through the whole batch
            time.sleep(0.001)
            if cancel():
                raise Cancelled
        return ok

    coordinator.APCCoordinator.store_checkpoint = store
    coordinator.APCCoordinator._flow_cancel = True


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


def install_memory_profile() -> None:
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
    """The manager for one loaded model, or None for an architecture whose file says the prefix
    cache cannot serve it.

    It keeps no full copies of its own: the conversation's cache is the in-memory checkpoint
    (:mod:`flow.runtime.session`), and this exists for the disk tier and the boundaries a run
    stores at. ``checkpoints`` counts those marks, not entries here.
    """
    disk_gb = float(settings.get("checkpoints_disk_gb", 0) or 0)
    shared = bool(settings.get("checkpoints_system_prompt", False))
    arch = archs.get(model.spec.arch)
    if arch is not None and not getattr(arch, "CHECKPOINTS", True):
        log.warning(log.line("chk", f"{name} -- off, {model.spec.arch} cannot use checkpoints"))
        return None
    install_hooks()
    interval = int(settings.get("checkpoints_interval", Settings().checkpoints_interval) or 0)
    manager = apc.from_env(model_namespace=namespace(settings, model), overrides={
        "enabled": True,
        "checkpoint_entries": 0,
        "checkpoint_interval_tokens": interval,
        # the cap turns the tier off, except for the shared checkpoint, which asks for it anyway
        "disk_path": str(Path(str(settings.get("checkpoints_dir", "~/.flow/checkpoints/")))
                         .expanduser()) if disk_gb or shared else None,
        "disk_enabled": bool(disk_gb or shared),
        "disk_max_gb": disk_gb or None,
        # mlx-vlm reserves a tenth of the machine's working set for every store, which on a
        # constrained box is more than the headroom a run leaves -- so stores are skipped at random
        # and the tier empties. Ask for the headroom flow already sets aside instead.
        "memory_reserve_gb": float(settings.get("memory_limit_headroom_mb", 256) or 0) / 1000,
    })
    apc.self_check_model_apc(getattr(model, "model", None), kv_bits=settings.get("kv_bits"),
                             log=False)
    manager.exact_cache_min_tokens = 1        # flow decides which boundaries are worth storing
    manager.flow_keep = set()                 # the boundaries of the request now running
    manager.flow_cancel = None                # and its cancel flag (see flow.server.app)
    manager.flow_close = getattr(arch, "CHECKPOINT_CLOSE", DEFAULT_CLOSE)
    record(manager, name)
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
        self.flow_disk = ()                   # the set the request now storing asks for
        self.pending: list = []               # [(cache_hash, tokens)] the tier has accepted

    def __getattr__(self, name):
        return getattr(self.disk, name)

    def find_exact_prefix(self, token_ids, **kw):
        out = self.disk.find_exact_prefix(token_ids, **kw)
        self.manager.flow_path = str(self.disk._exact_index.get(out[0])) if out else ""
        return out

    def load_exact_cache(self, cache_hash, **kw):
        started = time.perf_counter()
        out = self.disk.load_exact_cache(cache_hash, **kw)
        if out is not None:
            log.info(log.line("disk", f"{self.manager.flow_name} -- loaded {len(out[0])} tokens"
                                      f" in {brief(time.perf_counter() - started)}"))
        return out

    def save_exact_cache(self, cache_hash, token_ids, extra_hash, prompt_cache, **kw):
        if len(token_ids) not in self.flow_disk:
            return False
        ok = self.disk.save_exact_cache(cache_hash, token_ids, extra_hash, prompt_cache, **kw)
        if ok:
            self.pending.append((int(cache_hash), len(token_ids)))
            log.warning(log.line("disk", f"{self.manager.flow_name} -- saved {len(token_ids)} tok"))
        return ok


def report(name: str, manager) -> None:
    """Say so when the disk tier finishes a write: which file, and how big it got."""

    def on_write(count: int) -> None:
        manager._record_disk_writes(count)            # the manager's own accounting, kept
        for cache_hash, tokens in manager.disk.pending[:count]:
            path = Path(getattr(manager.disk, "_exact_index", {}).get(cache_hash) or "")
            size = path.stat().st_size if path.is_file() else 0
            log.debug(log.line("disk", f"{name} -- {tokens} tok, {human_bytes(size)}"
                                       f"\n{indented(str(path))}"))
        del manager.disk.pending[:count]

    def on_failure(count: int) -> None:
        manager._record_disk_write_failures(count)
        log.debug(log.line("disk", f"{name} -- write failed ({count})"))

    manager.disk.set_write_callbacks(on_write, on_failure)


# The marker the template writes at the end of every message, built so this file stays printable.
# It is the qwen family's; an architecture whose template closes a turn differently says so with
# CHECKPOINT_CLOSE in its own file under flow/formats/gguf/models/.
CLOSE = chr(60) + "|im_end|" + chr(62)
DEFAULT_CLOSE = CLOSE

# the markers already complained about once, so the warning is not per request
_warned: set = set()


def disk_set(bounds: list, settings: dict) -> set:
    """The boundaries the disk tier keeps: all of them under a cap; with the cap off, only the
    shared one (the first) when ``checkpoints_system_prompt`` asked for it."""
    if not float(settings.get("checkpoints_disk_gb", 0) or 0):
        return {bounds[0]} if settings.get("checkpoints_system_prompt") and bounds else set()
    return set(bounds)


def boundaries(tok, prompt: str, settings: dict, close: str = DEFAULT_CLOSE) -> list:
    """Token positions to checkpoint: the end of every message but the newest. The ids decide --
    one close marker per message, in order -- because the boundary has to be a position in the
    stream the model is fed, and re-encoding a prefix of the text does not always give one.

    ``close`` is the marker this architecture's template ends a turn with. A marker the vocabulary
    does not carry finds no boundary at all, and a conversation would silently run without
    checkpoints -- so it says so once."""
    ids = list(tok.encode(prompt, add_special_tokens=False))
    vocab = tok.get_vocab()
    if close not in vocab:
        if close not in _warned:
            _warned.add(close)
            log.warning(log.line("chk", f"no checkpoint boundary: {close!r} is not in this "
                                        f"tokenizer's vocabulary"))
        return []
    marker, newline = vocab[close], newline_id(tok)
    out = [i + 2 for i, t in enumerate(ids) if t == marker and ids[i + 1:i + 2] == [newline]]
    return out[:-1]                           # the newest turn has nothing after it


def newline_id(tok) -> int:
    """The id of the newline the template writes after every marker."""
    ids = list(tok.encode("\n", add_special_tokens=False))
    return ids[0] if len(ids) == 1 else -1
