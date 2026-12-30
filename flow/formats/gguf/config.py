"""The config a GGUF describes, built by flow itself -- no transformers.

A GGUF repo ships no ``config.json``: the metadata is the config, under llama.cpp's key names, with
the architecture's own prefix (``qwen35.``, ``llama.``, ...). Most of it maps to the same HF config
key for every architecture -- :data:`GENERIC` covers that -- so the generic path here derives the
shape, the vocabulary and the special tokens for any architecture. What only one architecture has
(the gated-delta block, the experts, the hyper-connections) lives in ``models/<arch>.py`` as
``KEYS`` (a direct lookup), ``DERIVED`` (arithmetic), ``DEFAULTS`` (what the file cannot state) and
``fix_config`` (a correction no table expresses); :func:`build` folds them in.

Explicit metadata/HF values always win. ``DEFAULTS`` are engine-compatible fallbacks for fields the
file does not state; they are not copied from a particular checkpoint.
"""

import copy

from . import models

# metadata suffix under the arch's prefix -> the HF config key, for the keys most arches share
GENERIC = {
    "embedding_length": "hidden_size",
    "block_count": "num_hidden_layers",
    "attention.head_count": "num_attention_heads",
    "attention.head_count_kv": "num_key_value_heads",
    "attention.key_length": "head_dim",
    "attention.layer_norm_rms_epsilon": "rms_norm_eps",
    "attention.layer_norm_epsilon": "rms_norm_eps",     # llama's spelling
    "context_length": "max_position_embeddings",
    "feed_forward_length": "intermediate_size",
}
# the tokenizer ids that name a special token, and the config key each becomes
SPECIAL_IDS = (("eos_token_id", "eos_token_id"), ("bos_token_id", "bos_token_id"),
               ("pad_token_id", "padding_token_id"))


def build(arch: str, metadata: dict, spec) -> tuple[dict, str, list]:
    """``(config, source, gaps)`` for the file this spec describes."""
    names = tuple(spec.tensors)
    module = models.get(arch)
    config = {}
    gaps = []
    for suffix, hf in GENERIC.items():
        if f"{arch}.{suffix}" in metadata:
            config[hf] = metadata[f"{arch}.{suffix}"]
    # block_count counts the MTP/nextn blocks too; the decoder stack stops before them
    mtp = metadata.get(f"{arch}.nextn_predict_layers", 0)
    if mtp and "num_hidden_layers" in config:
        config["num_hidden_layers"] -= mtp
    if module:
        for hf, suffix in getattr(module, "KEYS", {}).items():
            if f"{arch}.{suffix}" in metadata:
                config[hf] = metadata[f"{arch}.{suffix}"]
        for hf, derive in getattr(module, "DERIVED", {}).items():
            try:
                value = derive(metadata, arch)
            except models.DerivedRuleError as e:
                gaps.append(f"config: {hf}: {e}")
                continue
            if value is not None:
                config[hf] = value
        for hf, value in getattr(module, "DEFAULTS", {}).items():
            if hf not in config:
                config[hf] = copy.deepcopy(value)
            elif isinstance(value, dict) and isinstance(config[hf], dict):
                # Fill missing engine defaults without overwriting explicit HF/metadata fields.
                for key, default in value.items():
                    config[hf].setdefault(key, copy.deepcopy(default))
    # a float32 metadata value round-trips as 9.999999974752427e-07 for 1e-06, and an epsilon
    # that is not the one the checkpoint was trained with is not the same norm
    for key in ("rms_norm_eps",):
        if isinstance(config.get(key), float):
            config[key] = float(f"{config[key]:.6g}")
    config["model_type"] = getattr(module, "MODEL_TYPE", arch)
    config["vocab_size"] = metadata["tokenizer.ggml.tokens"]      # a length: arrays are counts
    config["tie_word_embeddings"] = "output.weight" not in names
    for hf, suffix in SPECIAL_IDS:
        config[hf] = metadata.get(f"tokenizer.ggml.{suffix}")
    for hf, suffix in getattr(module, "CONFIG_OVERRIDES", {}).items():
        value = metadata.get(f"{arch}.{suffix}")
        if value:
            config[hf] = value
    if module and hasattr(module, "fix_config"):
        config = module.fix_config(config, metadata, spec)
    if isinstance(config.get("rope_parameters"), dict):
        config["rope_parameters"].setdefault("rope_type", "default")
    return config, f"flow's builder ({arch})", gaps