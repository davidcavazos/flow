"""One package per format. Every plugin exposes ``inspect(path)``, ``build_tokenizer(spec)``,
``load(spec, options)`` (the budgets are the caller's) and ``mtp.load(spec, settings, arrays,
codecs)`` -- the format's answer to "where do this file's MTP tensors come from"; nothing else in
flow asks which format a spec came from."""

from pathlib import Path

from . import gguf, mlx

PLUGINS = {"gguf": gguf, "mlx": mlx}


def plugin_for(path):
    """The plugin that can read this path."""
    path = Path(path).expanduser()
    if path.suffix == ".gguf":
        return PLUGINS["gguf"]
    if path.is_dir() and (path / "config.json").exists():
        return PLUGINS["mlx"]
    supported = ", ".join(sorted(PLUGINS))
    raise ValueError(f"cannot tell which format {path} is -- supported: {supported}")
