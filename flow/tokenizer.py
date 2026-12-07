"""The tokenizer, behind the interface mlx-vlm asks for: ``get_vocab``, ``encode``, ``decode``,
``apply_chat_template``, the special ids.

Two ways to build it, one per format: a GGUF file describes its tokenizer in its header and
transformers' own torch-free builder assembles it; an MLX checkpoint directory ships a
``tokenizer.json``, which transformers reads directly. Both come back as the same class, so
nothing past here asks which format the spec came from.

``config`` is what the tokenizer was built with -- the chat template, the add_bos flag, the special
tokens. Where the wrapped tokenizer already has one of them (transformers' own tokenizers do), it
answers for itself.
"""

import datetime
from types import SimpleNamespace

import jinja2
from jinja2.ext import Extension
import mlx.core as mx
from mlx_vlm.tokenizer_utils import TokenizerWrapper
from transformers import AutoTokenizer
from transformers.integrations.gguf.gguf_tokenizer_mapping import (
    GGUF_TOKENIZER_MAPPING, convert_gguf_tokenizer)

SPECIAL_TOKENS = {"bos_token": "bos_token_id", "eos_token": "eos_token_id",
                  "unk_token": "unknown_token_id", "pad_token": "padding_token_id"}


class Generation(Extension):
    """The template's ``{% generation %}`` block, which transformers parses with its own tracker:
    the body renders verbatim (flow does not track assistant-token indices)."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_generation"), [], [], body).set_lineno(lineno)

    @jinja2.pass_eval_context
    def _generation(self, context, caller):
        return caller()


class Tokenizer:
    def __init__(self, tok, config: dict, type: str = "?", source: str = ""):
        self.tok, self.type, self.source = tok, type, source
        self.config = config or {}
        # assigned, not a property: a caller may hand in its own template
        self.chat_template = self.config.get("chat_template") \
            or getattr(self.tok, "chat_template", None)
        for name in SPECIAL_TOKENS:             # the token strings, which mlx-vlm asks the tokenizer for
            setattr(self, name, self.config.get(name) or getattr(tok, name, None))
        self.tokenizer = self                   # mlx-vlm's wrapper asks the backend for this

    @property
    def add_bos_token(self):
        return self.config.get("add_bos_token", getattr(self.tok, "add_bos_token", False))

    @property
    def vocab_size(self):
        return len(self.get_vocab())

    @property
    def special_token_ids(self):
        return {name: value for name, key in SPECIAL_TOKENS.items()
                if (value := self.config.get(key) or getattr(self.tok, key, None)) is not None}

    @property
    def bos_token_id(self):
        return self.special_token_ids.get("bos_token")

    @property
    def eos_token_id(self):
        return self.special_token_ids.get("eos_token")

    @property
    def pad_token_id(self):
        return self.special_token_ids.get("pad_token")

    @property
    def all_special_ids(self):
        return getattr(self.tok, "all_special_ids", [])

    @property
    def all_special_tokens(self):
        return getattr(self.tok, "all_special_tokens", [])

    def get_vocab(self):
        return self.tok.get_vocab()

    def encode(self, text, add_special_tokens=True):
        out = self.tok.encode(text, add_special_tokens=add_special_tokens)
        return out.ids if hasattr(out, "ids") else out     # tokenizers' Encoding, or a list

    def decode(self, ids):
        # the text keeps special tokens: some files mark the think markers as special (qwen4's
        # do), and the parsers need them -- a skipped marker swallows the answer into the reasoning
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs) -> str:
        env = jinja2.Environment(undefined=jinja2.StrictUndefined, extensions=[Generation])
        env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(ValueError(message))
        env.globals["strftime"] = lambda format, date=None: (date or datetime.datetime.now()) \
            .strftime(format)
        return env.from_string(self.chat_template).render(
            messages=messages, tools=tools,
            add_generation_prompt=add_generation_prompt, **kwargs)

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True,
                            tokenize=True, **kwargs):
        out = self.render(messages, tools, add_generation_prompt, **kwargs)
        return self.encode(out, add_special_tokens=False) if tokenize else out

    def __call__(self, prompts, add_special_tokens=True, padding=True, padding_side="left",
                 return_tensors="mlx", **kwargs):
        """A batch in, the ids and the mask out -- what mlx-vlm's input prep asks for."""
        batch = prompts if isinstance(prompts, list) else [prompts]
        ids = [self.encode(p, add_special_tokens=add_special_tokens) for p in batch]
        width = max(len(i) for i in ids)
        pad = self.pad_token_id if self.pad_token_id is not None else self.eos_token_id
        rows, mask = [], []
        for i in ids:
            gap = [pad] * (width - len(i))
            rows.append(gap + i if padding_side == "left" else i + gap)
            mask.append([0] * (width - len(i)) + [1] * len(i) if padding_side == "left"
                        else [1] * len(i) + [0] * (width - len(i)))
        return SimpleNamespace(input_ids=mx.array(rows), attention_mask=mx.array(mask))

    def wrapper(self):
        """This tokenizer in mlx-vlm's own wrapper -- what its generate path takes."""
        return Processor(self)


class Processor(TokenizerWrapper):
    """mlx-vlm's wrapper, made callable: its input prep calls the processor on the text, and
    ``__getattr__`` cannot forward a special method -- and it asks for ``.tokenizer``, which the
    wrapper would forward to the *backend* rather than to the tokenizer itself. Two lines of seam
    over the library's own class; everything else is mlx-vlm's."""

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)

    @property
    def tokenizer(self):
        return self._tokenizer


def build_gguf(arch: str, metadata: dict) -> Tokenizer:
    """The tokenizer a GGUF describes, built by transformers' own builder. The metadata has to
    carry the vocabulary and merge table in full -- arrays are lengths elsewhere."""
    grouped = {group: {name: metadata[f"tokenizer.{key}"]
                       for key, name in renames.items() if f"tokenizer.{key}" in metadata}
               for group, renames in GGUF_TOKENIZER_MAPPING.items()}
    tok, config = convert_gguf_tokenizer(arch, grouped["tokenizer"])
    if grouped["tokenizer"].get("tokenizer_type") == "llama":
        # older files carry no flag, and llama.cpp adds BOS to a sentencepiece vocabulary that
        # does not say otherwise
        config.setdefault("add_bos_token", True)
    elif grouped["tokenizer"].get("tokenizer_type") == "gemma4":
        config["add_bos_token"] = False       # the reference tokenizer adds no BOS
    for name, key in SPECIAL_TOKENS.items():
        tid = metadata.get(f"tokenizer.ggml.{key}")
        if tid is not None:
            config[key], config[name] = tid, grouped["tokenizer"]["tokens"][tid]
    config.setdefault("chat_template", metadata.get("tokenizer.chat_template"))
    return Tokenizer(tok, config, type=grouped["tokenizer"].get("tokenizer_type", "?"),
                     source="transformers' GGUF builder")


def build_dir(path) -> Tokenizer:
    """The tokenizer an MLX checkpoint directory ships."""
    tok = AutoTokenizer.from_pretrained(str(path))
    return Tokenizer(tok, {}, type=type(tok).__name__,
                     source="the checkpoint's tokenizer.json")


def count(tok, text: str) -> int:
    """How many tokens this tokenizer makes of that text."""
    return len(tok.encode(text))
