"""The generate loop: streaming in, aggregate out.

``generate`` returns a ``Stream`` - iterate it and it produces one ``Chunk`` per
token as it goes, so a caller prints the answer in real time instead of waiting
for the last token. Each chunk carries the *cumulative* counters, so a caller who
wants running numbers never has to add anything up, and the aggregate lands on
``stream.stats`` the moment the loop ends. That is not a promise: a pull iterator
is driven by the caller, so everything is known when it stops. ``result()`` is the
blocking form for callers that just want the whole answer.

Measuring per token is free here. The loop evaluates once per step to sample
anyway, so a timestamp and a peak-memory read ride along; the per-chunk objects
are noise next to a millisecond-scale step.

One loop serves both paths: ``drafts=0`` is plain greedy (the candidate chain is
just the greedy token, nothing to draft, nothing to verify), ``drafts=k`` is the
checkpoint's MTP block chaining k guesses that the same batched pass verifies.
"""

import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

import mlx.core as mx
from mlx_lm.sample_utils import greedy_sampler

__all__ = [
    "Chunk", "Stats", "Stream", "decode_step", "generate", "prefill",
]


@dataclass
class Chunk:
    """One generated token, plus the running totals up to and including it."""

    token: int
    text: str  # this token's text, as a delta from the previous chunk
    index: int  # 0-based position in the generated output
    tokens: int  # generated so far
    seconds: float  # decode seconds so far
    tokens_per_second: float
    peak_memory: int  # bytes
    drafted: int = 0  # guesses offered so far (0 unless this is an MTP run)
    accepted: int = 0  # guesses the model agreed with so far


@dataclass
class Stats:
    """The whole run. Filled in when the stream finishes."""

    text: str  # prompt + generated, what the generator decoded
    ids: list = field(default_factory=list)
    prompt_tokens: int = 0
    tokens: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    peak_memory: int = 0
    tokens_per_second: float = 0.0
    drafted: int = 0
    accepted: int = 0
    per_link: tuple = ((0,), (0,))  # offered/agreed per chain position
    # top-two logprob margin per generated token, the same number a cross-engine
    # comparison needs to tell a real disagreement from an argmax coin flip.
    margins: list = field(default_factory=list)


class Stream:
    """Iterate for chunks; ``stats`` is filled in when the loop finishes.

    Single pass: the state machine lives in the generator, so iterating twice
    does not restart the run. ``result()`` drains whatever is left, so a caller
    that consumed a few chunks can still ask for the total - its timings then
    include the pauses between chunks.
    """

    def __init__(self, model, tokenizer, prompt, max_tokens, sampler, drafts,
                 compile, margins=False):
        self.model, self.tokenizer = model, tokenizer
        self.prompt, self.max_tokens = prompt, max_tokens
        self.sampler = sampler or greedy_sampler
        self.drafts, self.compile = drafts, compile
        self.margins = margins  # record top-two margin per token (see Stats)
        self.text = ""  # generated text so far
        self.stats = None
        self._gen = None

    def __iter__(self) -> Iterator[Chunk]:
        if self._gen is None:
            self._gen = self._run()
        return self

    def __next__(self) -> Chunk:
        return next(self._gen)

    def result(self) -> Stats:
        """Drain the stream and return the aggregate."""
        for _ in self:
            pass
        return self.stats

    def _run(self):
        model, tokenizer = self.model, self.tokenizer
        pick = lambda lp: int(self.sampler(lp - mx.logsumexp(lp, keepdims=True)))

        def margin(lp):
            """Top-two logprob margin of one decision, in f32 so it is trustworthy.
            A divergence at a small margin is the f16 grid, not a disagreement."""
            lp = lp.astype(mx.float32)
            lp = lp - mx.logsumexp(lp, keepdims=True)
            top = mx.sort(lp.flatten())[::-1]
            mx.eval(top)
            return round(float(top[0] - top[1]), 4)

        def step(tokens, states, offset, n_last=0):
            """One pass -> (logits, last hidden, states). The verify pass wants a
            verdict per position (n_last=0); a rerun of the confirmed prefix only
            wants the last one, and the head is the expensive part.
            """
            hidden, states = model.forward(tokens, states, offset, n_last=n_last)
            return model.head(model.norm(hidden)), hidden[:, -1:], states

        # a compiled step needs static shapes, so compiling only serves the
        # one-shape path (drafts=0), and the offset travels as an array
        static = self.compile and not self.drafts
        runner = mx.compile(step) if static else step
        at = (lambda o: mx.array(o)) if static else (lambda o: o)

        ids = list(tokenizer.encode(self.prompt))
        n = len(ids)
        cap = n + self.max_tokens + self.drafts + 2  # the longest possible chain
        states = model.new_states(cap)
        mstates = model.mtp_states(cap) if self.drafts else None

        mx.reset_peak_memory()
        start = time.perf_counter()
        # the drafter attends over its own cache, so it wants the prompt in it;
        # plain greedy does not, and keeps nothing but the last position
        hidden, states = model.forward(mx.array([ids]), states, 0,
                                       n_last=0 if self.drafts else 1)
        if self.drafts:
            mstates = model.mtp_prefill(ids, hidden, mstates)
        hidden = hidden[:, -1:]
        logits = model.head(model.norm(hidden))
        mx.eval(logits)
        prefill_s = time.perf_counter() - start

        pos, emitted = n, []  # position the next token lands on
        all_margins = []  # top-two margin per generated token, when asked for
        offered, agreed = [0] * self.drafts, [0] * self.drafts
        # decode the prompt the same way the buffer gets decoded each step, so the
        # delta slicing lines up
        decoded, decode_s = tokenizer.decode(ids), 0.0
        start = time.perf_counter()

        while len(emitted) < self.max_tokens:
            token = pick(logits)
            head_margin = margin(logits) if self.margins else None
            if token == tokenizer.eos_token_id:
                break
            # the chain: the greedy token, then `drafts` guesses. The MTP pair for
            # a position is (embed of the token after it, the hidden at it).
            step_margins = [head_margin]  # one per emitted token, this step
            chain, mhidden, mpos = [token], hidden, pos - 1
            for i in range(self.drafts):
                offered[i] += 1
                dl, mhidden, mstates = model.mtp_step(
                    mx.array([[chain[-1]]]), mhidden, mstates, mpos
                )
                chain.append(pick(dl))
                mpos += 1

            # one batched pass, one verdict per link
            logits2, hidden2, states2 = runner(mx.array([chain]), states, at(pos))
            mx.eval(logits2)
            kept = 0
            while kept < self.drafts and pick(logits2[:, kept:kept + 1]) == chain[kept + 1]:
                agreed[kept] += 1
                if self.margins:
                    step_margins.append(margin(logits2[:, kept:kept + 1]))
                kept += 1

            if kept + 1 == len(chain):  # nothing dropped, so every write stands
                states, hidden, logits = states2, hidden2, logits2[:, -1:]
            else:  # the dropped links' rows sit past the read window; rerun the
                   # confirmed prefix for a state that matches what is kept
                logits, hidden, states = step(mx.array([chain[:kept + 1]]), states,
                                              at(pos), n_last=1)

            done = len(emitted) + kept + 1 >= self.max_tokens
            pos += kept + 1

            # step_margins is [head, link 0, link 1, ...], so it lines up with chain
            for i, t in enumerate(chain[:kept + 1]):
                emitted.append(t)
                if self.margins:
                    all_margins.append(step_margins[i])
                text = tokenizer.decode(ids + emitted)  # re-decode the buffer
                delta = text[len(decoded):]
                decoded = text
                self.text += delta
                now = time.perf_counter() - start
                yield Chunk(t, delta, len(emitted) - 1, len(emitted), now,
                            len(emitted) / now if now else 0.0,
                            mx.get_peak_memory(), sum(offered), sum(agreed))
            if done:
                break

        decode_s = time.perf_counter() - start
        if self.margins and len(all_margins) < len(emitted):
            all_margins.extend(None for _ in range(len(emitted) - len(all_margins)))
        self.stats = Stats(
            text=tokenizer.decode(ids + emitted),
            ids=ids + emitted,
            prompt_tokens=n,
            tokens=len(emitted),
            prefill_seconds=prefill_s,
            decode_seconds=decode_s,
            peak_memory=mx.get_peak_memory(),
            tokens_per_second=len(emitted) / decode_s if decode_s else 0.0,
            drafted=sum(offered),
            accepted=sum(agreed),
            per_link=(offered, agreed),
            margins=all_margins if self.margins else [],
        )


def prefill(model, tokens: mx.array, caches: list) -> tuple:
    """Run the prompt, filling the caches. Returns ``(logits, caches)``."""
    return model(tokens, caches, offset=0, n_last=1)


def decode_step(model, token: mx.array, caches: list, offset) -> tuple:
    """Advance one token. Returns ``(logits, caches)``."""
    return model(token.reshape(1, 1), caches, offset=offset, n_last=1)


def generate(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int = 64,
    sampler: Optional[Callable[[mx.array], mx.array]] = None,
    mtp: bool = False,
    drafts: int = 2,
    compile: bool = False,
    margins: bool = False,
) -> Stream:
    """Greedy-by-default generation, streamed one chunk per token.

    ``margins=True`` records the top-two logprob margin of every decision on
    ``stats.margins`` - the number that separates a real disagreement from an argmax
    coin flip at the f16 grid. It costs a sort per step.

    ``mtp=True`` uses the checkpoint's MTP block to chain ``drafts`` guesses that
    the verifying pass handles in one step - it needs a checkpoint that has one.
    Greedy verification is lossless: a guess is kept only if the main model, shown
    the same prefix, picks the same token. Exact text match with plain greedy
    holds while the greedy choices are confident; past that it does not, because
    batched and single-token passes agree to about 0.1 logprob (the f16 grid) and
    this family has top-two decisions inside that noise.

    On the 4B, measured: a main forward costs 16.4 ms for one token, 1.39x for two
    or three, 1.81x for five; an MTP step costs 0.18x a main step (the block is
    cheap, the shared head is not). So a chain pays only while the links keep
    coming off - k = 1 or 2 on this machine, and k >= 3 loses. The chain is worth
    most on a streaming model, where a step's cost is the weights crossing the SSD
    once no matter how many tokens it processes.
    """
    if mtp:
        if not getattr(model, "mtp", False):
            raise ValueError("mtp=True needs a model loaded with mtp=True")
        drafts = max(1, drafts)
    else:
        drafts = 0
    return Stream(model, tokenizer, prompt, max_tokens, sampler, drafts, compile,
                  margins)
