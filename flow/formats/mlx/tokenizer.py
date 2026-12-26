"""The tokenizer an MLX checkpoint directory ships: its ``tokenizer.json``, read as-is.

A directory carries a full ``tokenizer.json`` -- the vocabulary, the merges, the normalizer, the
pre-tokenizer, the decoder, the added tokens -- so there is nothing to assemble: the
``tokenizers`` library loads it directly, the same object a GGUF header builds to. What the JSON
does not carry is the chat template (a separate ``chat_template.jinja``) and the special-token
ids (the ``tokenizer_config.json`` names them as strings), and those are read alongside.
"""

import json

from tokenizers import Tokenizer as Backend

from flow.tokenizer import SPECIAL_TOKENS, Tokenizer


def build_tokenizer(spec):
    path = spec.path
    # a checkpoint whose native tokenizer is not a tokenizers.json (qwen4's is tiktoken) ships a
    # standard one under tokenizer-compat/ instead of at the root; the two encode identically
    tok_dir = path / "tokenizer-compat" if not (path / "tokenizer.json").exists() else path
    backend = Backend.from_file(str(tok_dir / "tokenizer.json"))
    config = {}
    config["chat_template"] = _chat_template(path, tok_dir)
    tc = _read_json(path / "tokenizer_config.json") or _read_json(tok_dir / "tokenizer_config.json")
    for name in ("add_bos_token", "add_eos_token", "add_prefix_space"):
        if name in tc:
            config[name] = tc[name]
    # the config names the special tokens as strings -- or as AddedToken dicts, the form many
    # repos' tokenizer_config.json uses; the ids live in the backend's added tokens
    for name, key in SPECIAL_TOKENS.items():
        string = tc.get(name)
        if isinstance(string, dict):
            string = string.get("content")
        if string is not None:
            config[name] = string
            tid = backend.token_to_id(string)
            if tid is not None:
                config[key] = tid
    return Tokenizer(backend, config, type=tc.get("tokenizer_class", "tokenizer.json"),
                     source=f"{tok_dir.name}/tokenizer.json")


def _chat_template(path, tok_dir):
    for jinja in (path / "chat_template.jinja", tok_dir / "chat_template.jinja"):
        if jinja.exists():
            return jinja.read_text()
    return _read_json(path / "tokenizer_config.json").get("chat_template") \
        or _read_json(tok_dir / "tokenizer_config.json").get("chat_template")


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}