"""Tokenizers built from GGUF vocab fields.

GGUF carries the vocab in its metadata (tokens / scores / token types), not as
an HF ``tokenizer.json``, so mlx-lm's tokenizer loader does not apply here. The
pre-tokenizer patterns are llama.cpp's (it ports the HF ``tokenizer.json`` ones).

    Tokenizer(fields) -> SPMTokenizer | BPETokenizer
"""

import heapq

import jinja2
from tokenizers import Regex
from tokenizers import Tokenizer as _HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE as BPEModel
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split

__all__ = ["BPETokenizer", "SPMTokenizer", "Tokenizer"]


def _raise(message):
    """The ``raise_exception`` global HF templates call."""
    raise ValueError(message)


def _strftime(format, *a, **kw):
    """The ``strftime`` global, called as ``strftime(format, date, utc=...)``."""
    import datetime

    date = a[0] if a else datetime.datetime.now()
    return date.strftime(format)


class Chat:
    """The GGUF chat template, rendered. The templates are the HF ones, so they
    need the globals transformers injects (``raise_exception``, ``strftime``) and
    the keywords the renderers pass (``tools``, ``add_generation_prompt``). Strict
    undefined, because a template asking for a variable we did not pass is a bug,
    not something to render as an empty string - and llama.cpp's renderer defines
    only those two, so matching it means leaving the rest undefined. Pass
    ``enable_thinking=True`` (or ``add_vision_id``, ``do_vision_count``) to ask
    for the branches those variables select.
    """

    chat_template = None

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        """``render([{"role": "user", "content": "..."}])`` -> the prompt string."""
        if not self.chat_template:
            raise ValueError("this GGUF has no chat template")
        env = jinja2.Environment(undefined=jinja2.StrictUndefined)
        env.globals.update({"raise_exception": _raise, "strftime": _strftime})
        # What llama.cpp's renderer passes. It leaves ``enable_thinking`` and the
        # vision flags undefined, and these templates branch on
        # ``enable_thinking is defined``, so "not passed" is the llama.cpp answer -
        # pass it (or any of these) explicitly to ask for the other branch.
        context = {"messages": messages, "tools": tools,
                   "add_generation_prompt": add_generation_prompt}
        context.update(kwargs)
        context.update(kwargs)
        return env.from_string(self.chat_template).render(**context)


class BPETokenizer(Chat):
    """Byte-level BPE from the GGUF vocab + merges, via the ``tokenizers`` lib."""

    # llama.cpp's pre-tokenizer patterns (tokenizer.ggml.pre -> regex)
    PATTERNS = {
        "qwen35": "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|"
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
        " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    }

    def __init__(self, fields: dict):
        tokens = fields["tokenizer.ggml.tokens"]
        types = fields["tokenizer.ggml.token_type"]
        merges = [tuple(m.split()) for m in fields["tokenizer.ggml.merges"]]
        pattern = self.PATTERNS.get(fields.get("tokenizer.ggml.pre", ""), None)
        if pattern is None:
            raise ValueError("no pre-tokenizer pattern for "
                             f"{fields.get('tokenizer.ggml.pre')!r}")
        self.bos_token_id = int(fields.get("tokenizer.ggml.bos_token_id", -1))
        self.eos_token_id = int(fields.get("tokenizer.ggml.eos_token_id", 0))
        self.add_bos_token = bool(fields.get("tokenizer.ggml.add_bos_token", False))
        self.chat_template = fields.get("tokenizer.chat_template")

        model = BPEModel({t: i for i, t in enumerate(tokens)}, merges)
        pre = Sequence([Split(Regex(pattern), "isolated"),
                        ByteLevel(add_prefix_space=False, trim_offsets=False,
                                  use_regex=False)])
        decoder = ByteLevelDecoder(add_prefix_space=False, trim_offsets=False,
                                   use_regex=False)
        self.backend = _HFTokenizer(model)
        self.backend.pre_tokenizer = pre
        self.backend.decoder = decoder
        # the chat/markup tokens are whole pieces, not merge candidates
        self.backend.add_special_tokens([t for t, ty in zip(tokens, types) if ty in (3, 4)])

    def encode(self, text: str, add_special_tokens: bool | None = None) -> list[int]:
        add = add_special_tokens if add_special_tokens is not None else self.add_bos_token
        ids = [self.bos_token_id] if (add and self.bos_token_id >= 0) else []
        return ids + self.backend.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.backend.decode(ids, skip_special_tokens=False)


class SPMTokenizer(Chat):
    """Sentencepiece tokenizer (llama.cpp SPM: scores drive the merges)."""

    """Sentencepiece tokenizer - greedy pair substitution driven by token scores."""

    def __init__(self, fields: dict):
        tokens = fields["tokenizer.ggml.tokens"]
        scores = fields["tokenizer.ggml.scores"]
        types = fields["tokenizer.ggml.token_type"]
        model = fields.get("tokenizer.ggml.model", "llama")
        assert model in ("llama", "spmd", "spm"), f"not an spm tokenizer: {model!r}"
        self.bos_token_id = int(fields.get("tokenizer.ggml.bos_token_id", 1))
        self.eos_token_id = int(fields.get("tokenizer.ggml.eos_token_id", 2))
        self.unk_token_id = int(fields.get("tokenizer.ggml.unknown_token_id", 0))
        self.add_bos_token = bool(fields.get("tokenizer.ggml.add_bos_token", True))
        self.space_prefix = bool(fields.get("tokenizer.ggml.add_space_prefix", True))
        # text -> (score, id); NORMAL(1) and UNUSED(5) take part in merges
        self.vocab = {
            t.encode(): (s, i)
            for i, (t, s, ty) in enumerate(zip(tokens, scores, types))
            if ty in (1, 5)
        }
        self.byte = {  # BYTE(6) tokens, keyed by the character they stand for
            chr(int(t[3:5], 16)): i
            for i, (t, ty) in enumerate(zip(tokens, types))
            if ty == 6
        }
        self.chat_template = fields.get("tokenizer.chat_template")
        self.id2text = {i: t for i, t in enumerate(tokens)}

    def encode(self, text: str, add_special_tokens: bool | None = None) -> list[int]:
        add_bos = self.add_bos_token if add_special_tokens is None else add_special_tokens
        ids = [self.bos_token_id] if add_bos else []
        if self.space_prefix:
            text = " " + text
        return ids + self._encode(text.replace(" ", "\u2581"))

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id2text.get(i, "").replace("\u2581", " ") for i in ids)

    def _encode(self, text: str) -> list[int]:
        cps = list(text)  # one symbol per code point
        n = [1] * len(cps)
        prev = [i - 1 for i in range(len(cps))]
        nxt = [i + 1 if i + 1 < len(cps) else -1 for i in range(len(cps))]
        rev = {}  # merged text -> (left, right), to unwind merges afterwards
        queue = []

        def text_of(i, size):
            return "".join(cps[i : i + size])

        def try_add(left, right):
            if left < 0 or right < 0:
                return
            size = n[left] + n[right]
            hit = self.vocab.get(text_of(left, size).encode())
            if hit is None:
                return
            rev[text_of(left, size)] = (left, right)
            heapq.heappush(queue, (-hit[0], left, right, size))  # best score first

        for i in range(1, len(cps)):
            try_add(i - 1, i)

        while queue:
            _, left, right, size = heapq.heappop(queue)
            if not n[left] or not n[right] or n[left] + n[right] != size:
                continue
            n[left] += n[right]  # merge right into left
            n[right] = 0
            end = nxt[right]
            nxt[left] = end
            if end >= 0:
                prev[end] = left
            try_add(prev[left], left)
            try_add(left, nxt[left])

        ids, i = [], 0
        while i >= 0:
            if n[i]:
                self._piece_ids(text_of(i, n[i]), rev, n, ids)
            i = nxt[i]
        return ids

    def _piece_ids(self, piece, rev, n, ids):
        hit = self.vocab.get(piece.encode())
        if hit is not None:
            ids.append(hit[1])
        elif piece in rev:  # unwind the merge that produced this piece
            l, r = rev[piece]
            self._piece_ids(piece[: n[l]], rev, n, ids)
            self._piece_ids(piece[n[l] :], rev, n, ids)
        else:  # byte fallback
            ids.extend(self.byte.get(c, self.unk_token_id) for c in piece)


def Tokenizer(fields: dict):
    """Build the tokenizer a GGUF's vocab fields describe."""
    model = fields.get("tokenizer.ggml.model", "llama")
    cls = BPETokenizer if model in ("gpt2", "bpe") else SPMTokenizer
    return cls(fields)
