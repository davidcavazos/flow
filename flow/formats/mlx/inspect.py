"""What an MLX checkpoint is: its ``config.json`` and the safetensors headers. Nothing loaded."""

import json
import struct
from pathlib import Path

from transformers import AutoConfig

from flow.runtime import partition
from flow.spec import ModelSpec, TensorRef
from flow.tokenizer import build_dir


def safetensors_header(path) -> dict:
    """The header JSON: ``{name: {dtype, shape, data_offsets}}`` -- the file's own index."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def inspect(path) -> ModelSpec:
    path = Path(path).expanduser()
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise ValueError(f"{path}: no safetensors files")
    with open(path / "config.json") as f:
        spec = ModelSpec(path=path, format="mlx", files=files, metadata=json.load(f))
    spec.config = AutoConfig.from_pretrained(str(path)).to_dict()
    spec.model_type = spec.config.get("model_type", "")
    for f in files:
        for name, entry in safetensors_header(f).items():
            if name == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            spec.tensors[name] = TensorRef(name=name, file=str(f), offset=start,
                                           nbytes=end - start, shape=tuple(entry["shape"]),
                                           dtype=entry["dtype"].lower(), target=name)
    spec.notes = ["config: the checkpoint's own config.json",
                  "name map: the checkpoint's own names"]
    spec.on_disk_bytes = sum(r.nbytes for r in spec.tensors.values())
    # mlx-vlm's own partition: the routed experts are what can live on SSD instead of in memory.
    # The MTP block's tensors are marked here and stream nowhere -- the drafter owns them (flow.mtp)
    mtp_names = sorted(n for n in spec.tensors if n.startswith("mtp."))
    if mtp_names:
        spec.mtp = {"names": mtp_names,
                    "bytes": sum(spec.tensors[n].nbytes for n in mtp_names)}
    spec.stream_kinds = {n: "expert" for n in
                         {s for v in partition.plan(list(spec.tensors))["experts"].values()
                          for _key, s, _mode in v}}
    return spec


def build_tokenizer(spec: ModelSpec):
    return build_dir(spec.path)
