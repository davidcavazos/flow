"""The conversation's cache: one KV buffer, rewound by trimming.

A turn's prompt extends the last one, so the cache the last turn left behind already holds the
shared prefix. Reusing it in place -- trim back to the prefix, prefill only what is new -- costs
nothing. What blocks it is the hybrid layers: their recurrent state cannot be trimmed, it has to be
put back. So a checkpoint here is that constant state at a boundary, not a copy of the KV: tens of
megabytes per turn instead of the whole cache.

A rewind to a length with no mark of its own restores the nearest mark below it and lets the model
recompute the gap -- the tail of the turn being edited. Turns after a rewind are overwritten, and
their marks go with them.
"""

from collections import OrderedDict


class Session:
    """One conversation's live cache, the tokens it covers, and the state at its boundaries.

    ``limit`` is how many boundaries to keep. A mark holds the recurrent state of the hybrid layers
    -- constant, tens of MB, and the same at any context length -- so the count is a memory choice,
    not one that scales with the conversation.
    """

    def __init__(self, limit: int = 5):
        from mlx_vlm.generate.common import PromptCacheState
        self.limit = max(1, int(limit))
        self.state = PromptCacheState()
        self._shared = PromptCacheState.find_prefix_length.__get__(self.state)
        self.state.find_prefix_length = self.prefix_of
        self.marks = OrderedDict()           # {length: [constant state per cache entry]}

    # -- the boundaries ---------------------------------------------------------------

    def mark(self, length: int, prompt_cache, token_ids=None) -> None:
        """Record the state at a boundary that a trim cannot undo -- the recurrent state -- and the
        tokens it was taken from.

        Through the cache's own snapshot, because an untrimmable cache is more than its arrays: an
        ``ArraysCache`` also carries ``lengths`` and ``left_padding``, and a mark that keeps only
        the arrays restores a state whose lengths belong to a later position. The snapshot hands
        back references, and the state it points at is a *list* the cache writes in place on every
        later turn -- the arrays themselves are replaced, never mutated, so :meth:`_detach` copies
        the list (cheap) and keeps the array references; without it a later turn overwrites the
        boundary's state and the rewind restores the wrong one.

        The tokens are what makes a mark safe to reuse: a conversation re-renders its template every
        turn, so the cache's history and a mark's history part ways where the rendering changed, and
        a mark taken past that point holds another turn's tokens in its window. :meth:`prefix_of`
        only offers marks whose tokens the new prompt reproduces.
        """
        self.marks[length] = {
            "cache": {i: self._detach(entry.prefix_cache_snapshot())
                      for i, entry in enumerate(prompt_cache)
                      if not entry.is_trimmable()},
            "tokens": list(token_ids) if token_ids is not None else []}
        while len(self.marks) > self.limit:
            self.marks.popitem(last=False)

    def rewind_to(self, prefix_len: int):
        """The longest marked length at or below ``prefix_len``, and the cache put back to it."""
        found = [n for n in self.marks if n <= prefix_len]
        if not found:
            return None
        length = max(found)
        self._rewind(length)
        return length

    def _rewind(self, length: int) -> None:
        """Put the cache back to ``length``: the marked state, every per-token buffer trimmed."""
        drop = len(self.state.token_ids or []) - length
        marked = self.marks[length]["cache"]
        for i, entry in enumerate(self.state.cache):
            if i in marked:
                # restored to ``length`` by the mark: trimming it again would go past the boundary.
                # Detached again so the cache writes into its own list, not the mark's.
                entry.prefix_cache_restore(self._detach(marked[i]))
            elif drop:
                self._trim(entry, drop)
        self.state.token_ids = self.state.token_ids[:length]

    @staticmethod
    def _detach(snapshot):
        """Copy the snapshot's mutable containers so neither a later turn nor the restore can
        write through the mark. Only the state list is mutable; mlx arrays are replaced, never
        written in place, so their references are safe to keep."""
        out = dict(snapshot)
        if isinstance(out.get("state"), list):
            out["state"] = list(out["state"])
        return out

    @staticmethod
    def _trim(entry, drop: int) -> None:
        """Move one per-token buffer back ``drop`` tokens. It keeps the tokens; they are
        overwritten by the turn that follows."""
        if not int(getattr(entry, "offset", 0) or 0):
            return
        entry.trim(drop)
        # the indexer keeps its own per-token keys, outside the quantized buffers
        for name in ("index_keys", "index_position_ids"):
            value = getattr(entry, name, None)
            if value is not None:
                setattr(entry, name, value[:, :entry.offset])

    # -- mlx-vlm's hooks ---------------------------------------------------------------

    def prefix_of(self, token_ids, **kw) -> int:
        """How far ``token_ids`` agrees with the cache, snapped down to a mark whose tokens it
        reproduces.

        The mark is what the cache can be put back to; the tokens between it and the real prefix
        are the gap the model recomputes. A mark whose tokens differ inside that gap is not a
        rollback point at all -- its window state belongs to another turn's text -- so it is skipped
        and the next one down is offered.
        """
        from flow import log
        shared = self._shared(token_ids, **kw)
        ids = list(token_ids)
        candidates = [n for n in self.marks if n <= shared]
        found = [n for n in candidates if self.marks[n]["tokens"] == ids[:n]]
        skipped = [n for n in candidates if n not in found]
        if skipped:
            log.debug(f"session: marks {skipped} skipped -- their tokens differ from the prompt's "
                      f"inside the shared prefix (another turn's rendering); offering "
                      f"{max(found) if found else 0}")
        return max(found) if found else 0

    def owns(self, cache) -> bool:
        return self.state.cache is cache


CURRENT = None                    # the conversation running now; one generation at a time
_ORIG_TRIM = None


def install() -> None:
    """Open mlx-vlm's trim gate once: a marked length is a rollback it can perform."""
    global _ORIG_TRIM
    from mlx_vlm.generate import dispatch
    if _ORIG_TRIM is not None:
        return
    _ORIG_TRIM = dispatch._prefix_cache_trim_amount
    dispatch._prefix_cache_trim_amount = _gate


def _gate(cache, prefix_len):
    """mlx-vlm's gate, opened for the lengths this conversation has a mark for."""
    session = CURRENT
    if session is not None and session.owns(cache):
        length = session.rewind_to(prefix_len)
        if length is not None:
            from flow import progress
            progress.note_lookup(length, 0.0)   # what the conversation's own cache served
            return 0                      # rewound here; the gate's own trim is not needed
    return _ORIG_TRIM(cache, prefix_len)