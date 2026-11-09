"""GGUF checkpoints in, a runnable model out."""

from flow.gguf import load_gguf
from flow.models import MODELS
from flow.tokenizer import Tokenizer

__all__ = ["load"]


def load(path: str, mtp: bool = False, rope: str | None = None):
    """Load a GGUF file -> ``(model, tokenizer)``.

    ``mtp`` enables the multi-token-prediction layer when the checkpoint has one
    (the last block), so it can draft tokens for speculative decoding.

    Weights are mmap views of the file (mlx-kquant's zero-copy loader), so a
    large model costs its resident pages, not its file size.
    """
    arrays, codecs, metadata, shapes = load_gguf(path)
    arch = metadata["general.architecture"]
    if arch not in MODELS:
        raise ValueError(
            f"no flow model for architecture {arch!r} "
            f"(have: {', '.join(sorted(MODELS))})"
        )
    module = MODELS[arch]
    args = module.args_from_metadata(metadata, shapes)
    if rope is not None:
        args.rope_style = rope  # the CLI override, see flow/rope.py
    model = module.Model(args, arrays, codecs, shapes, mtp=mtp)
    return model, Tokenizer(metadata)
