"""Inspect the test corpus: tinygen's llama checkpoint (two layers), GGUF and MLX."""

from pathlib import Path

import pytest

pytest.importorskip("torch", reason="the fixtures are generated with torch")

import tinygen
from flow.cli import main
from flow.inspect import inspect
from flow.spec import TensorRef

MODELS_DIR = Path(__file__).parent / "models"
GGUF = MODELS_DIR / "llama" / "bf16.gguf"
MLX = MODELS_DIR / "llama" / "bf16-mlx"


@pytest.fixture(scope="module", autouse=True)
def corpus():
    """Generate the llama fixtures on first use."""
    if not (MLX / "config.json").exists() or tinygen.stale("llama"):
        tinygen.generate("llama", MLX)
    if not GGUF.exists():
        tinygen.to_gguf("llama", MLX, GGUF, "bf16")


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
    from gguf import GGUFReader
    tensors = spec.to_dict()["tensors"]
    assert len(tensors) == len(GGUFReader(str(GGUF)).tensors)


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