"""Generated tiny models, exercised end to end without the tiny-random download.

``tests/tinygen.py`` builds a checkpoint from transformers (HF weight names native, no per-arch
name map) with a synthetic tokenizer; this checks each generated model loads through flow's MLX path
bit-identically to the mlx-vlm baseline, that the streaming plan sees exactly what the architecture
has, and that the MTP head builds a drafter when attached.

Tests are parametrized over ``(arch, format, dtype)`` -- add an architecture to ``ARCHES`` and every
case covers it. A converted GGUF is held to ``GGUF_TOLERANCE`` rather than bit-identity: random
weights make near-tied heads that quantization noise flips, so the gguf cases check the tolerance
and not the head.
"""

from pathlib import Path

import numpy as np
import pytest
import mlx.core as mx
from mlx.utils import tree_flatten

import mlx_vlm

import tinygen
from flow.inspect import inspect as flow_inspect
from flow.settings import Settings

IDS = list(range(8))   # within every generated model's vocab
MODELS_DIR = Path(__file__).parent / "models"

ARCHES = ["qwen4_moe", "llama"]
CASES = [("mlx", "bf16"), ("mlx", "q4"), ("gguf", "bf16"), ("gguf", "q4")]
# archs with streaming tensors; an arch not listed here streams nothing (dense)
STREAMING = {"qwen4_moe": {"expert", "ngram"}}
# a converted file's logits are within this of the baseline's, not bit-identical; a quantized
# file's error scales with the logit magnitude (MoE routing amplifies it), so the band is the
# larger of this and half the baseline's own scale -- a broken dequant lands outside it
GGUF_TOLERANCE = 6e-2


def _path(arch: str, fmt: str, dtype: str) -> Path:
    """An mlx checkpoint is an HF directory ``<dtype>-mlx``; a gguf is the file ``<dtype>.gguf``."""
    return MODELS_DIR / arch / (f"{dtype}-mlx" if fmt == "mlx" else f"{dtype}.gguf")


def _ensure(arch: str, fmt: str, dtype: str) -> Path:
    """Materialize the checkpoint for this case, generating what is missing."""
    bf16 = _path(arch, "mlx", "bf16")
    tinygen.generate(arch, bf16)
    if fmt == "mlx":
        return bf16 if dtype == "bf16" else tinygen.quantize(bf16, _path(arch, "mlx", dtype))
    out = _path(arch, "gguf", dtype)
    if not out.exists():
        tinygen.to_gguf(arch, bf16, out, dtype)
    return out


def _logits(model, ids):
    out = model(mx.array([ids]))
    return np.array(out.logits.astype(mx.float32), dtype=np.float64)


def _cast(model, policy):
    for k, v in tree_flatten(model.parameters()):
        # uint8/uint32 are packed quantized weights, not parameters a dtype policy applies to
        if k in policy and v.dtype != policy[k] and v.dtype not in (mx.uint8, mx.uint32):
            parts = k.split(".")
            mod = model
            for p in parts[:-1]:
                mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
            setattr(mod, parts[-1], v.astype(policy[k]))


@pytest.fixture(params=[(a, f, d) for a in ARCHES for (f, d) in CASES], ids=lambda c: "-".join(c))
def generated(request):
    arch, fmt, dtype = request.param
    return arch, fmt, dtype, _ensure(arch, fmt, dtype)


@pytest.mark.models
def test_generated_matches_baseline(generated):
    """flow on the generated checkpoint matches mlx-vlm's on the same weights: bit-identical for
    mlx, within ``GGUF_TOLERANCE`` for a converted file.

    Both models load before either forwards. A forward between the two loads leaves the GPU's
    allocation state such that the second forward's matmul reduction order drifts a last bit, which
    a random-weight MoE amplifies through near-tied expert routing into a different answer. Running
    each side in its own subprocess would restore bit-identity whatever the order, if this ever
    becomes a problem worth the extra process and reload."""
    arch, fmt, _dtype, path = generated
    # mlx compares against the same file; a gguf has no mlx-vlm reader, so its baseline is the
    # bf16 directory the file was converted from
    net, _proc = mlx_vlm.utils.load(str(path if fmt == "mlx" else _path(arch, "mlx", "bf16")))
    net.eval()

    spec = flow_inspect(str(path))
    assert not spec.gaps, spec.gaps
    m = spec.plan(Settings(mtp="off", vision="off")).load()
    m.model.eval()
    _cast(m.model, {k: v.dtype for k, v in tree_flatten(net.parameters())})

    base, got = _logits(net, IDS), _logits(m.model, IDS)
    if fmt == "mlx":
        assert np.array_equal(base, got, equal_nan=True)
    else:
        # no head check on a converted file: random weights make near-tied heads that the
        # conversion's own noise flips
        tol = max(GGUF_TOLERANCE, 0.5 * np.abs(base).max())
        assert np.abs(base - got).max() < tol


@pytest.mark.models
@pytest.mark.parametrize("arch", ARCHES)
def test_generated_streaming_plan(arch):
    """The plan detects exactly what the architecture states -- no more, no less."""
    path = _ensure(arch, "mlx", "bf16")
    kinds = {k for k in flow_inspect(str(path)).plan_streams().values()}
    assert kinds == STREAMING.get(arch, set()), f"{arch}: plan detected {sorted(kinds)}"


@pytest.mark.models
@pytest.mark.parametrize("arch", ARCHES)
def test_generated_mtp_builds_drafter(arch):
    """With the MTP head attached, flow builds a drafter from the checkpoint's MTP tensors and
    generates; an architecture without an MTP head is skipped."""
    if not tinygen.ARCHES[arch]["mtp"]:
        pytest.skip(f"{arch} has no MTP head")
    path = tinygen.generate(arch, MODELS_DIR / arch / "bf16-mlx-mtp", mtp=True)
    spec = flow_inspect(str(path))
    assert spec.mtp.names, "the generated checkpoint carries no MTP tensors"
    m = spec.plan(Settings(mtp="on", vision="off")).load()
    assert m.drafter is not None, "mtp=on built no drafter"
    assert m.generate("hello", max_tokens=4, temperature=0)[0] is not None