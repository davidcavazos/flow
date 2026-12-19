"""The tokenizer a GGUF header describes, built by flow itself -- no transformers.

A GGUF carries no ``tokenizer.json``: the vocabulary, the merges and the special-token ids live in
its metadata under llama.cpp's key names. :func:`build_tokenizer` reads those and assembles a
``tokenizers.Tokenizer`` directly, the same object an MLX directory's ``tokenizer.json`` loads to,
so both formats hand back an equivalent tokenizer.

The family is ``tokenizer.ggml.model`` (``gpt2`` byte-level BPE, ``llama`` sentencepiece BPE); the
split regex is ``tokenizer.ggml.pre``. Everything else -- the vocabulary, the merges, the special
tokens, the chat template -- is read off the file.
"""

from tokenizers import AddedToken, Regex
from tokenizers import decoders, models, normalizers, pre_tokenizers, processors
from tokenizers import Tokenizer as Backend

from flow.tokenizer import SPECIAL_TOKENS, Tokenizer

from . import header

# llama.cpp metadata key -> the name this module gives it
TOKEN_KEYS_RENAME = {
    "ggml.model": "tokenizer_type", "ggml.pre": "pre_tokenizer_type",
    "ggml.tokens": "tokens", "ggml.scores": "scores", "ggml.token_type": "token_type",
    "ggml.merges": "merges", "ggml.add_space_prefix": "add_prefix_space",
    # spelled the way flow.tokenizer.SPECIAL_TOKENS names them
    "ggml.bos_token_id": "bos_token_id", "ggml.eos_token_id": "eos_token_id",
    "ggml.unknown_token_id": "unknown_token_id", "ggml.padding_token_id": "padding_token_id",
}
CONFIG_KEYS_RENAME = {"chat_template": "chat_template",
                      "ggml.add_bos_token": "add_bos_token", "ggml.add_eos_token": "add_eos_token"}
# the ids that name a special token, and the config key each becomes
SPECIAL_IDS = {"bos_token_id": "bos_token", "eos_token_id": "eos_token",
               "unk_token_id": "unk_token", "pad_token_id": "pad_token"}

# how each ``tokenizer.ggml.pre`` splits text, so the merges apply the way they were learned
SPLITS = {
    "qwen35": (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
               r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
    "qwen2": (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
              r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
    "llama-bpe": (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
                  r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
    "llama3": (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
               r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
}
# the pre names that share a split
for _alias in ("llama-v3", "falcon3", "falcon-h1", "pixtral", "lfm2"):
    SPLITS[_alias] = SPLITS["llama3"]
for _alias in ("deepseek-r1-qwen", "kormo", "f2llmv2", "megrez"):
    SPLITS[_alias] = SPLITS["qwen2"]


def build_tokenizer(spec):
    """The tokenizer this GGUF describes. The header has to carry the vocabulary and merges in
    full -- :data:`flow.formats.gguf.header.TOKEN_KEYS` keeps them; every other array is a length."""
    meta = header.read(spec.files[0], header.TOKEN_KEYS)[0]
    tok = {name: meta[f"tokenizer.{key}"] for key, name in TOKEN_KEYS_RENAME.items()
           if f"tokenizer.{key}" in meta}
    config = {name: meta[f"tokenizer.{key}"] for key, name in CONFIG_KEYS_RENAME.items()
              if f"tokenizer.{key}" in meta}
    kind = tok.get("tokenizer_type", "llama")
    if kind not in _BACKENDS:
        raise ValueError(f"tokenizer family {kind!r} is not built "
                         f"(supported: {', '.join(sorted(_BACKENDS))})")
    backend = _BACKENDS[kind](tok, config, meta)
    _add_special_tokens(backend, tok)
    _add_special_ids(config, tok)
    return Tokenizer(backend, config, type=kind, source="flow's GGUF builder")


def _bpe(tok, byte_fallback):
    vocab = {token: i for i, token in enumerate(tok["tokens"])}
    merges = tok.get("merges")
    merges = [tuple(m.split(" ")) for m in merges] if merges else _derive_merges(tok)
    return models.BPE(vocab, merges, byte_fallback=byte_fallback)


def _derive_merges(tok):
    """A sentencepiece file carries no BPE merges. Recover them from the vocabulary the way
    transformers does: a merge is any token that splits cleanly into two vocabulary tokens, ranked
    by the score the merged token carries, highest first."""
    tokens, scores = tok["tokens"], tok.get("scores")
    if not scores:
        return []
    vocab = {token: scores[i] for i, token in enumerate(tokens)}
    known = set(tokens)
    merges = []
    for token, score in vocab.items():
        local = []
        for i in range(1, len(token)):
            left, right = token[:i], token[i:]
            if left in known and right in known:
                local.append((left, right, score))
        local.sort(key=lambda m: (vocab[m[0]], vocab[m[1]]), reverse=True)
        merges.extend(local)
    merges.sort(key=lambda m: m[2], reverse=True)
    return [(left, right) for left, right, _ in merges]


def _gpt2(tok, config, meta):
    """Byte-level BPE: the file's vocabulary is already in the byte alphabet, so it is the model's
    as-is. The split regex, when the file names one, goes in front of the byte-level pass."""
    t = Backend(_bpe(tok, byte_fallback=False))
    if meta.get("tokenizer.ggml.normalizer.nfc"):
        t.normalizer = normalizers.NFC()
    split = SPLITS.get(tok.get("pre_tokenizer_type"))
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    t.pre_tokenizer = (pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(split), behavior="isolated"),
                                                byte_level]) if split else byte_level)
    t.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    t.post_processor = processors.ByteLevel(trim_offsets=False)
    return t


def _llama(tok, config, meta):
    """Sentencepiece BPE: ``▁`` marks a space, the Metaspace pre-tokenizer restores it, and the
    decoder folds ``▁`` back and falls back to bytes for anything the vocabulary lacks."""
    t = Backend(_bpe(tok, byte_fallback=True))
    t.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first", split=False)
    t.decoder = decoders.Sequence([
        decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
        decoders.Strip(content=" ", left=1, right=0)])
    # llama.cpp adds BOS to a sentencepiece vocabulary that does not say otherwise
    config.setdefault("add_bos_token", True)
    return t


# gemma4's vocabulary is a sentencepiece BPE, which _llama builds
_BACKENDS = {"gpt2": _gpt2, "llama": _llama, "gemma4": _llama}


def _add_special_ids(config, tok):
    """The special-token ids and their strings, in the config flow's Tokenizer reads them from --
    the backend (a bare ``tokenizers.Tokenizer``) has no such attributes."""
    tokens = tok["tokens"]
    for name, key in SPECIAL_TOKENS.items():
        tid = tok.get(key)
        if tid is not None:
            config[key], config[name] = tid, tokens[tid]


def _add_special_tokens(backend, tok):
    """The tokens the file marks control (type 3) become special, the ones it marks user-defined
    (type 4) become plain added tokens -- without this they get cut into pieces instead of
    staying whole."""
    tokens, types = tok["tokens"], tok.get("token_type") or ()
    special = [AddedToken(tokens[i], normalized=False, special=True)
               for i, t in enumerate(types) if t == 3]
    if special:
        backend.add_special_tokens(special)
    vocab = backend.get_vocab()
    added = [AddedToken(tokens[i], normalized=False, special=False)
             for i, t in enumerate(types) if t == 4 and tokens[i] in vocab]
    if added:
        backend.add_tokens(added)