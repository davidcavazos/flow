"""What a GGUF is, from its headers alone: the config, the tensors and their byte ranges.

The streaming plan is not decided here -- ``flow.inspect.sizes`` asks the spec (format-agnostic);
this plugin only states the file's facts."""

from pathlib import Path

from flow.spec import ModelSpec, TensorRef
from . import config, header, models, names, vision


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

    spec.config, source, gaps = config.build(spec.arch, metadata, spec)
    spec.gaps += gaps
    if spec.config:
        shapes = {name: ref.shape for name, ref in spec.tensors.items()}
        map, stacked, map_source = names.build(spec.arch, metadata, tuple(spec.tensors),
                                               spec.config, shapes)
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
    spec.checkpoints = bool(getattr(module, "CHECKPOINTS", True))
    spec.checkpoint_close = getattr(module, "CHECKPOINT_CLOSE", "")
    spec.on_disk_bytes = sum(r.nbytes for r in spec.tensors.values())
    # a stacked tensor is several tensors in one: its slices are what the tree holds and what the
    # store serves, so they are entries of their own -- the parent's bytes are counted once above
    for name, parts in stacked.items():
        ref = spec.tensors[name]
        per = ref.nbytes // ref.shape[parts[0].axis]
        rows = 0
        for part in parts:
            shape = list(ref.shape)
            shape[part.axis] = part.rows
            spec.tensors[part.name] = TensorRef(
                name=part.name, file=ref.file, offset=ref.offset + rows * per,
                nbytes=part.rows * per, shape=tuple(shape), dtype=ref.dtype,
                target=part.target, ops=part.ops)
            rows += part.rows
    # the vision tower, when an mmproj file ships beside the model: its config joins the spec's so
    # the tree builds the tower to the file's shape, and its tensors are the tower's weights
    mmproj = vision.find(path)
    if mmproj is not None:
        found, facts, unknown = vision.facts(mmproj)
        if found is None:
            why = (f", and {len(unknown)} tensors flow cannot place (the first is {unknown[0]})"
                   if unknown else " and its metadata is not one flow reads")
            spec.notes.append(f"vision: {mmproj.name} is a tower flow cannot build{why}")
        else:
            vision_config, spec.vision = found, facts
            if spec.config:
                spec.config["vision_config"] = vision_config
            spec.on_disk_bytes += spec.vision["bytes"]
    # the MTP block is the layers after the decoder stack: an architecture that declares MTP names
    # them here, and they stream nowhere -- the drafter owns them (flow.runtime.mtp)
    if spec.config and (hasattr(module, "MTP_SPECIAL") or hasattr(module, "MTP_SPLIT")):
        n = spec.config.get("num_hidden_layers") or 0
        mtp_names = [name for name in spec.tensors
                     if name.startswith("blk.") and int(name.split(".")[1]) >= n]
        if mtp_names:
            spec.mtp = {"names": sorted(mtp_names),
                        "bytes": sum(spec.tensors[name].nbytes for name in mtp_names)}
    return spec
