"""A generated tiny model, exercised end to end without the tiny-random download.

``tests/tinygen.py`` builds a checkpoint from mlx-vlm's own config and tree, with a synthetic
tokenizer; this checks the generated model loads through flow's MLX path bit-identically to the
mlx-vlm baseline, and that the streaming plan sees what the architecture has (experts and the
n-gram table). The GGUF path needs a converter-recognized tokenizer (qwen4 hash-detects the
pre-tokenizer), so it is not covered here.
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
GENERATED = Path(__file__).parent / "models" / "generated-qwen4-moe"


@pytest.fixture(scope="module")
def generated():
    return tinygen.generate("qwen4_moe", GENERATED)


def _logits(model, ids):
    out = model(mx.array([ids]))
    return np.array(out.logits.astype(mx.float32), dtype=np.float64)


@pytest.mark.models
def test_generated_mlx_matches_baseline(generated):
    """flow's MLX path on the generated checkpoint is bit-identical to mlx-vlm's on the same file."""
    net, _proc = mlx_vlm.utils.load(str(generated))
    net.eval()
    base = _logits(net, IDS)

    spec = flow_inspect(str(generated))
    assert not spec.gaps, spec.gaps
    m = spec.plan(Settings(mtp="off", vision="off")).load()
    m.model.eval()

    policy = {k: v.dtype for k, v in tree_flatten(net.parameters())}
    for k, v in tree_flatten(m.model.parameters()):
        if k in policy and v.dtype != policy[k] and v.dtype != mx.uint8:
            parts = k.split(".")
            mod = m.model
            for p in parts[:-1]:
                mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
            setattr(mod, parts[-1], v.astype(policy[k]))

    assert np.array_equal(base, _logits(m.model, IDS), equal_nan=True)


@pytest.mark.models
def test_generated_streaming_plan(generated):
    """The plan detects what the architecture states: routed experts and the n-gram table."""
    spec = flow_inspect(str(generated))
    kinds = {k for k in spec.plan_streams().values()}
    assert {"expert", "ngram"} <= kinds, f"plan detected {sorted(kinds)}"