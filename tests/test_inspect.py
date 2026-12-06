"""Inspect the test corpus. The GGUF here is the canary: 11 MB, one layer, llama arch."""

from pathlib import Path

import pytest

from flow.cli import main
from flow.inspect import inspect
from flow.model import TensorRef

GGUF = Path(__file__).parent / "models" / "Tiny-LLM-IQ4_XS.gguf"
MLX = Path(__file__).parent / "models" / "Tiny-LLM-mlx"


@pytest.fixture(scope="module")
def spec():
    return inspect(GGUF)


def test_supported(spec):
    assert spec.format == "gguf" and spec.arch == "llama"
    assert spec.supported and not spec.gaps
    assert spec.model_type == "llama"


def test_sizes(spec):
    assert spec.on_disk_bytes == sum(r.nbytes for r in spec.tensors.values()) > 0
    for ref in spec.tensors.values():
        assert ref.offset + ref.nbytes <= GGUF.stat().st_size


def test_name_map(spec):
    assert spec.tensors["token_embd.weight"].target == "model.embed_tokens.weight"
    assert spec.tensors["blk.0.ffn_gate.weight"].target == "model.layers.0.mlp.gate_proj.weight"
    assert isinstance(spec.tensors["output_norm.weight"], TensorRef)


def test_tokenizer(spec):
    tok = spec.tokenizer
    assert tok.vocab_size == 32000 and tok.type == "llama"
    assert tok.encode("hello") and tok.decode(tok.encode("hello"))


def test_json(spec):
    assert spec.to_dict()["supported"] and len(spec.to_dict()["tensors"]) == 12


def test_cli(capsys):
    assert main(["inspect", str(GGUF)]) == 0
    assert "supported" in capsys.readouterr().out


def test_mlx_checkpoint():
    spec = inspect(MLX)
    assert spec.format == "mlx" and spec.model_type == "llama"
    assert spec.supported and not spec.gaps
    assert spec.tokenizer.vocab_size == 32000
    assert spec.on_disk_bytes == sum(r.nbytes for r in spec.tensors.values()) > 0
    for ref in spec.tensors.values():
        assert ref.offset + ref.nbytes <= Path(ref.file).stat().st_size
