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
        map, map_source = names.build(spec.arch, metadata, tuple(spec.tensors), spec.config)
        for name, ref in spec.tensors.items():
            ref.target, ref.ops = map.get(name, (name, ()))
        renamed = sum(1 for ref in spec.tensors.values() if ref.target != ref.name)
        spec.notes = [f"config: {source}", f"name map: {map_source} "
                      f"({renamed} of {len(spec.tensors)} names)"]
    spec.model_type = getattr(models.get(spec.arch), "MODEL_TYPE", "") \
        or spec.config.get("model_type", "")
    spec.on_disk_bytes = sum(r.nbytes for r in spec.tensors.values())
    spec.streamed = streamed(spec)
    spec.streamable_bytes = sum(spec.tensors[n].nbytes for n in spec.streamed)
    spec.resident_bytes = spec.on_disk_bytes - spec.streamable_bytes      # at a zero budget
    return spec


def streamed(spec: ModelSpec) -> list:
    """The names the store may take -- the architecture's table, matched against the file. Only a
    codec tensor can live there: the store hands the gather kernels the file's own bytes."""
    table = getattr(models.get(spec.arch), "STREAMED", {})
    return sorted(n for n, r in spec.tensors.items()
                  if any(n.endswith(suffix) for suffix in table) and r.dtype in CODEC_GEOMETRY)


def build_tokenizer(spec: ModelSpec):
    # the builder wants the vocabulary and the merge table in full; every other array stays a length
    return build_gguf(spec.arch, header.read(spec.files[0], header.TOKEN_KEYS)[0])
