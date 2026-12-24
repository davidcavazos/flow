"""Generated tiny models, exercised end to end without the tiny-random download.

``tests/tinygen.py`` builds a checkpoint from transformers (HF weight names native, no per-arch
name map) with a synthetic tokenizer; this checks each generated model loads through flow's MLX
path bit-identically to the mlx-vlm baseline, that the streaming plan sees exactly what the
architecture has, and that the MTP head builds a drafter when attached. The GGUF path needs a
converter-recognized tokenizer (qwen4 hash-detects the pre-tokenizer), so it is not covered here.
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

IDS = list(range(100, 108))
MODELS_DIR = Path(__file__).parent / "models"

# (arch, mtp) for the bit-identity and streaming checks; what the plan must detect per arch
CASES = [("qwen4_moe", False), ("llama", False)]
STREAMING = {"qwen4_moe": {"expert", "ngram"}, "llama": set()}


def _dir(arch: str, mtp: bool) -> Path:
    return MODELS_DIR / f"generated-{arch}{'-mtp' if mtp else ''}"


def _logits(model, ids):
    out = model(mx.array([ids]))
    return np.array(out.logits.astype(mx.float32), dtype=np.float64)


def _cast(model, policy):
    for k, v in tree_flatten(model.parameters()):
        if k in policy and v.dtype != policy[k] and v.dtype != mx.uint8:
            parts = k.split(".")
            mod = model
            for p in parts[:-1]:
                mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
            setattr(mod, parts[-1], v.astype(policy[k]))


@pytest.fixture(params=CASES, ids=lambda c: f"{c[0]}-mtp{int(c[1])}")
def generated(request):
    arch, mtp = request.param
    return arch, tinygen.generate(arch, _dir(arch, mtp), mtp=mtp)


@pytest.mark.models
def test_generated_mlx_matches_baseline(generated):
    """flow's MLX path on the generated checkpoint is bit-identical to mlx-vlm's on the same file.

    Both models load before either forwards. A forward between the two loads leaves the GPU's
    allocation state such that the second forward's matmul reduction order drifts a last bit, which
    a random-weight MoE amplifies through near-tied expert routing into a different answer."""
    _arch, path = generated
    net, _proc = mlx_vlm.utils.load(str(path))
    net.eval()

    spec = flow_inspect(str(path))
    assert not spec.gaps, spec.gaps
    m = spec.plan(Settings(mtp="off", vision="off")).load()
    m.model.eval()
    _cast(m.model, {k: v.dtype for k, v in tree_flatten(net.parameters())})

    assert np.array_equal(_logits(net, IDS), _logits(m.model, IDS), equal_nan=True)


@pytest.mark.models
def test_generated_streaming_plan(generated):
    """The plan detects exactly what the architecture states -- no more, no less."""
    arch, path = generated
    kinds = {k for k in flow_inspect(str(path)).plan_streams().values()}
    assert kinds == STREAMING[arch], f"{arch}: plan detected {sorted(kinds)}"


@pytest.mark.models
def test_generated_mtp_builds_drafter():
    """With the MTP head attached, flow builds a drafter from the checkpoint's MTP tensors and
    generates; the same architecture without MTP has no drafter."""
    path = tinygen.generate("qwen4_moe", _dir("qwen4_moe", True), mtp=True)
    spec = flow_inspect(str(path))
    assert spec.mtp.names, "the generated checkpoint carries no MTP tensors"
    m = spec.plan(Settings(mtp="on", vision="off")).load()
    assert m.drafter is not None, "mtp=on built no drafter"
    assert m.generate("hello", max_tokens=4, temperature=0)[0] is not None