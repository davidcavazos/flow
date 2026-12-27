"""Hand-rolled MTP heads for the architectures transformers does not build natively.

transformers has no MTP head for qwen4_moe / qwen3_5 / qwen3_5_moe, but the HF checkpoints carry
one and the GGUF converter exports it (as ``nextn.*``). Both the synthetic-checkpoint generator and
tinygen attach the same head, so it lives here once. The head mirrors the source checkpoint's own
structure (tinygen's proven fixture); llm-compressor's MTP compat was considered and rejected --
this is three small, well-defined functions with no extra dependency.

No flow import: the generator's worker keeps flow out of the process (the installed gguf would
shadow the vendored gguf-py), so this module imports only torch / transformers / copy.
"""

import copy

import torch


def _backbone(model):
    return model.model.language_model


def _device(model):
    """The backbone's device: meta for the generator's zero-memory model, otherwise CPU."""
    return next(_backbone(model).parameters()).device


def qwen4_mtp(model, config=None) -> None:
    """Two projections, two pre-fusion norms, one QSA decoder layer and the shared
    hyper-connection mixer -- the source checkpoint's own MTP structure."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm
    tc = _backbone(model).config
    width, device = tc.hidden_size, _device(model)
    model.mtp = torch.nn.ModuleDict({
        "fc_embedding": torch.nn.Linear(width, width, bias=False, dtype=torch.bfloat16, device=device),
        "fc_hidden": torch.nn.Linear(width, width, bias=False, dtype=torch.bfloat16, device=device),
        "pre_fc_norm_embedding": Qwen4MoeTextRMSNorm(width, eps=tc.rms_norm_eps).to(torch.bfloat16).to(device),
        "pre_fc_norm_hidden": Qwen4MoeTextRMSNorm(width * tc.hc_count, eps=tc.rms_norm_eps).to(torch.bfloat16).to(device),
        "layers": torch.nn.ModuleList([copy.deepcopy(_backbone(model).layers[-1])]),
        "hyper_connection_mixer": copy.deepcopy(_backbone(model).hyper_connection_mixer),
    })


def qwen35_mtp(model, config=None) -> None:
    """An fc, two pre-fusion norms, a final norm and one full-attention decoder layer."""
    backbone = _backbone(model)
    tc, device = backbone.config, _device(model)
    width = tc.hidden_size
    norm = type(backbone.layers[-1].input_layernorm)
    model.mtp = torch.nn.ModuleDict({
        "fc": torch.nn.Linear(width * 2, width, bias=False, dtype=torch.bfloat16, device=device),
        "pre_fc_norm_embedding": norm(width, eps=tc.rms_norm_eps).to(torch.bfloat16).to(device),
        "pre_fc_norm_hidden": norm(width, eps=tc.rms_norm_eps).to(torch.bfloat16).to(device),
        "norm": norm(width, eps=tc.rms_norm_eps).to(torch.bfloat16).to(device),
        "layers": torch.nn.ModuleList([copy.deepcopy(backbone.layers[-1])]),
    })


MTP_BY_MODEL_TYPE = {
    "qwen4_moe": qwen4_mtp,
    "qwen3_5": qwen35_mtp,
    "qwen3_5_moe": qwen35_mtp,
}


def attach(model, model_type: str) -> bool:
    """Attach the MTP head for ``model_type`` if it has one; True when attached."""
    fn = MTP_BY_MODEL_TYPE.get(model_type)
    if fn is None:
        return False
    fn(model)
    return True