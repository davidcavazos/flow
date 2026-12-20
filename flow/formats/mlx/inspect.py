"""What an MLX checkpoint is: its ``config.json`` and the safetensors headers. Nothing loaded.

The streaming plan is not decided here -- ``flow.inspect.sizes`` asks the spec (format-agnostic);
this plugin only states the file's facts."""

import json
import struct
from pathlib import Path

from flow.spec import ModelSpec, MTP, TensorRef, Vision


def safetensors_header(path) -> tuple[dict, int]:
    """The header JSON -- ``{name: {dtype, shape, data_offsets}}``, the file's own index -- and
    where the payload begins (8 bytes of length plus the header itself): ``data_offsets`` are
    payload-relative, and the store reads absolute file offsets."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(n)
    return json.loads(raw), 8 + n


def inspect(path) -> ModelSpec:
    path = Path(path).expanduser()
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise ValueError(f"{path}: no safetensors files")
    with open(path / "config.json") as f:
        config = json.load(f)
    spec = ModelSpec(path=path, format="mlx", files=files, metadata=config)
    # the directory's config.json is already the HF config; flow reads it as-is
    spec.config = config
    spec.model_type = config.get("model_type", "")
    for f in files:
        header, payload = safetensors_header(f)
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            spec.tensors[name] = TensorRef(name=name, file=str(f), offset=payload + start,
                                           nbytes=end - start, shape=tuple(entry["shape"]),
                                           dtype=entry["dtype"].lower(), target=name)
    spec.notes = ["config: the checkpoint's own config.json",
                  "name map: the checkpoint's own names"]
    spec.on_disk_bytes = sum(r.nbytes for r in spec.tensors.values())
    # the vision tower's tensors, when the checkpoint carries them (a text-only one has none)
    vision_names = sorted(n for n in spec.tensors if n.startswith(("model.visual.", "visual.")))
    if vision_names:
        spec.vision = Vision(names=tuple(vision_names),
                             bytes=sum(spec.tensors[n].nbytes for n in vision_names))
    # The MTP block's tensors are marked here and stream nowhere -- the drafter owns them (flow.runtime.mtp)
    mtp_names = sorted(n for n in spec.tensors if n.startswith("mtp."))
    if mtp_names:
        spec.mtp = MTP(names=tuple(mtp_names),
                       bytes=sum(spec.tensors[n].nbytes for n in mtp_names))
    return spec
