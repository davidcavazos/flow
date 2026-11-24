"""What a GGUF is, from its headers alone: the config, the tensors and their byte ranges."""

from pathlib import Path

from mlx_kquant.codec_geometry import CODEC_GEOMETRY

from flow.model import ModelSpec, TensorRef
from flow.tokenizer import build_gguf
from . import config, header, models, names


def inspect(path) -> ModelSpec:
    paths = header.shards(path)
    metadata = {}
    spec = ModelSpec(path=Path(path), format="gguf", files=paths)
    for i, p in enumerate(paths):
        meta, tensors = header.read(p)
        metadata |= meta                      # a split file keeps its metadata in part 1
        for name, (shape, dtype, offset, nbytes) in tensors.items():
            spec.tensors[name] = TensorRef(name=name, file=str(p), offset=offset, nbytes=nbytes,
                                           shape=shape, dtype=dtype)
    spec.arch = metadata.get("general.architecture", "")
    spec.metadata = metadata

    spec.config, source, gaps = config.build(spec.arch, metadata, tuple(spec.tensors))
    spec.gaps += gaps
    if spec.config:
        map, map_source = names.build(spec.arch, tuple(spec.tensors))
        for name, ref in spec.tensors.items():
            ref.target, ref.ops = map.get(name, (name, ()))
        renamed = sum(1 for ref in spec.tensors.values() if ref.target != ref.name)
        spec.notes = [f"config: {source}", f"name map: {map_source} "
                      f"({renamed} of {len(spec.tensors)} names)"]

    spec.model_type = getattr(models.get(spec.arch), "MODEL_TYPE", "") \
        or spec.config.get("model_type", "")
    spec.on_disk_bytes = sum(r.nbytes for r in spec.tensors.values())
    spec.streamable_bytes = sum(r.nbytes for r in spec.tensors.values()
                                if r.dtype in CODEC_GEOMETRY)
    spec.resident_bytes = spec.on_disk_bytes        # nothing streams yet
    return spec


def build_tokenizer(spec: ModelSpec):
    # the builder wants the vocabulary and the merge table in full; every other array stays a length
    return build_gguf(spec.arch, header.read(spec.files[0], header.TOKEN_KEYS)[0])
