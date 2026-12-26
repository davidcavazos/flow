"""The conversation cache's rewind invariant, fast and model-free: a mark is a rollback point only
for the tokens it was taken from. A conversation re-renders its template each turn, so a mark taken
past where the rendering changed holds another turn's tokens in its window -- offering it would
restore the wrong state. This is the invariant behind the gemma4 turn-2 rewind drift, and it is pure
logic: no cache, no model."""

from flow.runtime.session import Session


def _session(marks):
    s = Session(limit=3)
    s.marks = {n: {"cache": {}, "tokens": toks} for n, toks in marks.items()}
    return s


def test_prefix_of_offers_only_marks_the_prompt_reproduces():
    s = _session({10: list(range(1, 11)),
                  20: list(range(1, 21))})
    # the prompt shares 20 tokens with the cache but reproduces only mark 10's: the rendering
    # changed at 10, so mark 20 holds another turn's tokens and is skipped
    s._shared = lambda token_ids, **kw: 20
    prompt = list(range(1, 11)) + [99] * 10
    assert s.prefix_of(prompt) == 10


def test_prefix_of_offers_the_mark_when_the_prompt_reproduces_it():
    s = _session({10: list(range(1, 11)),
                  20: list(range(1, 21))})
    s._shared = lambda token_ids, **kw: 20
    assert s.prefix_of(list(range(1, 21))) == 20


def test_prefix_of_falls_to_zero_when_no_mark_is_reproduced():
    s = _session({10: list(range(1, 11))})
    s._shared = lambda token_ids, **kw: 20
    assert s.prefix_of([99] * 20) == 0