"""What a GGUF is, from its headers alone: the config, the tensors and their byte ranges."""

from pathlib import Path

from flow.runtime import stream
from flow.spec import ModelSpec, TensorRef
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
        map, stacked, map_source = names.build(spec.arch, metadata, tuple(spec.tensors), spec.config)
        for name, ref in spec.tensors.items():
            ref.target, ref.ops = map.get(name, (name, ()))
            ref.slices = stacked.get(name, ())
        renamed = sum(1 for ref in spec.tensors.values() if ref.target != ref.name)
        spec.notes = [f"config: {source}", f"name map: {map_source} "
                      f"({renamed} of {len(spec.tensors)} names)"]
        if stacked:
            spec.notes.append(f"{len(stacked)} tensors are stacked inside another, each sliced "
                              f"along its rows into {sum(len(v) for v in stacked.values())} landings")
    module = models.get(spec.arch)
    spec.model_type = getattr(module, "MODEL_TYPE", "") or spec.config.get("model_type", "")
    spec.on_disk_bytes = sum(r.nbytes for r in spec.tensors.values())
    spec.stream_kinds = stream.kinds(spec, getattr(module, "STREAMED", {}))
    # the MTP block is the layers after the decoder stack: an architecture that declares MTP names
    # them here, and they stream nowhere -- the drafter owns them (flow.mtp)
    if spec.config and (hasattr(module, "MTP_SPECIAL") or hasattr(module, "MTP_SPLIT")):
        n = spec.config.get("num_hidden_layers") or 0
        mtp_names = [name for name in spec.tensors
                     if name.startswith("blk.") and int(name.split(".")[1]) >= n]
        if mtp_names:
            spec.mtp = {"names": sorted(mtp_names),
                        "bytes": sum(spec.tensors[name].nbytes for name in mtp_names)}
    return spec


def build_tokenizer(spec: ModelSpec):
    # the builder wants the vocabulary and the merge table in full; every other array stays a length
    return build_gguf(spec.arch, header.read(spec.files[0], header.TOKEN_KEYS)[0])
