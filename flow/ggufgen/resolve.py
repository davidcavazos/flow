"""Resolve ``HF_MODEL`` to a local directory: a path, a repo id, or an HF URL."""

import re
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / "tests" / "models" / "_configs" / "_snapshots"

# everything but weights: config, tokenizer assets (including custom .py tokenizers), templates
IGNORE = ["*.safetensors", "*.bin", "*.gguf", "*.h5", "*.pth", "*.msgpack", "*.ot"]


def resolve(model: str) -> Path:
    path = Path(model)
    if (path / "config.json").is_file():
        return path
    repo = model
    match = re.match(r"https://huggingface\.co/([^/]+/[^/?#]+)", model)
    if match:
        repo = match.group(1)
    if repo.count("/") != 1:
        raise ValueError(f"not a local directory with config.json, and not a repo id: {model}")
    dest = CACHE / repo.replace("/", "__")
    snapshot_download(repo_id=repo, local_dir=str(dest), ignore_patterns=IGNORE)
    if not (dest / "config.json").is_file():
        raise FileNotFoundError(f"{repo} has no config.json")
    return dest