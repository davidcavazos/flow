"""The ``<arch>_custom.py`` stub (§9): the flow-side facts the generator cannot derive, listed as
comments with the generator's error breakdown as the guide. An all-comment module never silently
overrides a rule; declared inspection residuals still require an explicit custom fallback.
"""


def custom_stub(arch: str, summary: dict) -> str:
    """The stub text: a docstring with the error breakdown, then the flow-side symbols this arch
    may need, commented out for the maintainer to fill in."""
    lines = [f'"""{arch} custom rules -- a stub from `flow generate-gguf-arch --emit-custom`.',
             "",
             "The JSON (<arch>.json) carries the derived rules (NAME_MAP, ROOT_MAP, OPS, KEYS,",
             "SPLIT). This module carries what the generator cannot: fill in the symbols below",
             "as needed. An absent symbol normally falls back at the use site; a declared inspection "
             "residual is an error until its named custom rule is supplied.",
             ""]
    categories = summary.get("categories") or {}
    if categories:
        lines.append("Generator errors not yet compiled -- grow the vocabulary, or express here:")
        for category, count in sorted(categories.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"  {category}: {count}")
        ops = summary.get("ops") or {}
        if ops:
            lines.append("  op kinds: " + ", ".join(f"{k}={v}" for k, v in sorted(ops.items())))
    lines.append('"""')
    lines += ["",
              "# Flow-side symbols this arch may need (uncomment and fill; residuals require one):",
              "# MODEL_TYPE = ...",
              "# PREFIX = ...",
              "# DEFAULTS = {...}",
              "# BACKED = (...)",
              "# DERIVED = {...}          # arithmetic over the metadata",
              "# REORDER = {...}          # the converter's row permutation",
              "# SWAP = {...}",
              "# FUSED = {...}            # file tensors stacked into one module",
              "# MTP_SPECIAL = {...}",
              "# MTP_SPLIT = {...}",
              "# CHECKPOINT_CLOSE = ...",
              "# def fix_config(config, metadata, spec): ...",
              "# def shard_table(name, shape, metadata, config): ...",
              "# def split_rows(suffix, config): ...",
              "# def split_axis(suffix): ..."]
    return "\n".join(lines) + "\n"