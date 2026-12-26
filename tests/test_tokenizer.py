"""The tokenizer seam, fast and model-free: flow's Processor must infer the same streaming
detokenizer mlx-vlm's ``load_tokenizer`` infers, from the same ``tokenizer.json``. The naive
detokenizer renders byte-fallback pieces differently from the SPM/BPE incremental ones, and that
divergence once made flow's text grow a trailing token on real tokenizers; this pins the contract
without loading a model."""

from functools import partial
from pathlib import Path

import pytest
from tokenizers import Tokenizer as Backend
from mlx_vlm.tokenizer_utils import load_tokenizer, make_streaming_detokenizer

from flow.tokenizer import Tokenizer, Processor, _detokenizer_class

CACHE = Path(__file__).parent / "models" / "_tokenizers"
MODELS = Path(__file__).parent / "models"

ARCHES = sorted(p.name for p in CACHE.iterdir() if p.is_dir()) if CACHE.exists() else []


def _tokenizer_json(arch: str):
    """The arch's ``tokenizer.json``: the cached repo assets, or the generated checkpoint's compat
    copy (qwen4's native tokenizer is tiktoken)."""
    for path in (CACHE / arch / "tokenizer.json",
                 MODELS / arch / "bf16-mlx" / "tokenizer.json",
                 MODELS / arch / "bf16-mlx" / "tokenizer-compat" / "tokenizer.json"):
        if path.exists():
            return path
    return None


def _as_class(detokenizer):
    """A detokenizer class as ``(class, keywords)``, unwrapping a ``functools.partial``."""
    if isinstance(detokenizer, partial):
        return detokenizer.func, tuple(sorted(detokenizer.keywords.items()))
    return detokenizer, ()


@pytest.mark.parametrize("arch", ARCHES)
def test_detokenizer_class_matches_mlx_vlm(arch):
    path = _tokenizer_json(arch)
    if path is None:
        pytest.skip(f"{arch}: no tokenizer.json cached")
    backend = Backend.from_file(str(path))
    flow = _as_class(_detokenizer_class(Tokenizer(backend, {})))
    mlx = _as_class(load_tokenizer(path.parent, return_tokenizer=False))
    assert flow == mlx, (
        f"{arch}: flow infers {flow[0].__name__}{flow[1] or ''}, mlx-vlm infers "
        f"{mlx[0].__name__}{mlx[1] or ''} -- flow's text would render differently from the "
        f"baseline's; check flow.tokenizer._detokenizer_class against the decoder in "
        f"{path.name}")


@pytest.mark.parametrize("arch", ARCHES)
def test_processor_detokenizes(arch):
    """Smoke: the Processor's detokenizer renders a token sequence without tripping over the
    wrapper -- the incremental detokenizers index the backend's vocab, which the wrapper must
    carry, and dispatch copies and resets the detokenizer per run."""
    path = _tokenizer_json(arch)
    if path is None:
        pytest.skip(f"{arch}: no tokenizer.json cached")
    backend = Backend.from_file(str(path))
    proc = Processor(Tokenizer(backend, {}))
    detok = make_streaming_detokenizer(proc)
    ids = sorted(backend.get_vocab().values())[:8]
    for token in ids:
        detok.add_token(token)
    detok.finalize()
    assert isinstance(detok.text, str)