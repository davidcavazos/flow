"""Run the vendored converter in-process on the synthetic checkpoint and record everything it
does: every writer call, every torch op under the tensor pipeline, every hparams read/write, and
every filter_tensors decision. Each event carries the converter ``file:line`` that produced it.

Nothing is written to disk: the writer's file methods are no-ops, and the tensor index is served
arange tensors from the inventory (weightless, deterministic -- every permutation and split shows
up as an explicit index pattern).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
LLAMA_CPP = REPO_ROOT / "tests" / "models" / "llama.cpp"

FTYPES = {"f32": "ALL_F32", "f16": "MOSTLY_F16", "bf16": "MOSTLY_BF16"}

# ops whose index operands expose the permutation/split structure
_INDEX_OPS = ("index_select", "gather", "take", "index", "scatter")
_INDEX_CAP = 1024


class Recorder:
    """The trace: an ordered list of events, plus the current producer region (tag_producers)."""

    def __init__(self):
        self.events: list[dict] = []
        self.current: dict | None = None

    def add(self, kind: str, **payload):
        self.events.append({"seq": len(self.events), "kind": kind, **payload})

    def count(self, kind: str) -> int:
        return sum(1 for e in self.events if e["kind"] == kind)


def _loc() -> str | None:
    """file:line of the innermost vendored-converter frame on the stack."""
    prefix = str(LLAMA_CPP) + os.sep
    frame = sys._getframe(1)
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(prefix):
            return f"{name[len(prefix):]}:{frame.f_lineno}"
        frame = frame.f_back
    return None


def _jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    item = getattr(value, "item", None)  # numpy scalars
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return repr(value)


def setup_paths() -> None:
    """The vendored gguf-py and conversion packages, ahead of anything installed."""
    for path in (LLAMA_CPP / "gguf-py", LLAMA_CPP):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def install_writer_hooks(gguf, rec: Recorder) -> None:
    """Record every metadata write and tensor write; never touch the filesystem."""
    writer = gguf.GGUFWriter

    for name in sorted(dir(writer)):
        if not name.startswith("add_") or name in ("add_tensor", "add_tensor_info"):
            continue
        original = getattr(writer, name, None)
        if not callable(original) or getattr(original, "_ggufgen", False):
            continue

        def wrap(original=original, name=name):
            def wrapper(self, *args, **kwargs):
                rec.add("writer", method=name, args=[_jsonable(a) for a in args],
                        kwargs={k: _jsonable(v) for k, v in kwargs.items()}, location=_loc())
                return original(self, *args, **kwargs)
            wrapper._ggufgen = True
            return wrapper

        setattr(writer, name, wrap())

    original_add_tensor = writer.add_tensor

    def add_tensor(self, name, tensor, raw_shape=None, raw_dtype=None, **kwargs):
        try:
            shape = list(raw_shape if raw_shape is not None else tensor.shape)
            # quantized data arrives as bytes; state the logical shape, as the writer does
            if shape is not None and raw_dtype is not None and tensor.dtype == np.uint8:
                shape = list(gguf.quant_shape_from_byte_shape(shape, raw_dtype))
        except AttributeError:
            shape = None  # a chunked tensor without a materialized shape
        rec.add("tensor", name=name, shape=shape, dtype=str(getattr(tensor, "dtype", "?")),
                raw_dtype=raw_dtype.name if raw_dtype is not None else None,
                producer=rec.current, location=_loc())
        return original_add_tensor(self, name, tensor, raw_shape=raw_shape,
                                   raw_dtype=raw_dtype, **kwargs)

    writer.add_tensor = add_tensor

    for name in ("write_header_to_file", "write_kv_data_to_file", "write_tensors_to_file", "close"):
        original = getattr(writer, name)

        def wrap(original=original, name=name):
            def wrapper(self, *args, **kwargs):
                rec.add("write_skip", method=name, location=_loc())
            return wrapper

        setattr(writer, name, wrap())


class TrackedDict(dict):
    """A hparams dict that records every read and write."""

    def __init__(self, mapping, rec: Recorder):
        super().__init__(mapping)
        self._rec = rec

    def _hit(self, op: str, key):
        self._rec.add("hparam", op=op, key=_jsonable(key), location=_loc())

    def __getitem__(self, key):
        self._hit("read", key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._hit("read", key)
        return super().get(key, default)

    def __contains__(self, key):
        self._hit("read", key)
        return super().__contains__(key)

    def __setitem__(self, key, value):
        self._hit("write", key)
        super().__setitem__(key, value)

    def setdefault(self, key, default=None):
        self._hit("write", key)
        return super().setdefault(key, default)

    def update(self, *args, **kwargs):
        self._hit("write", "<update>")
        super().update(*args, **kwargs)

    def pop(self, *args, **kwargs):
        self._hit("write", f"<pop {args}>")
        return super().pop(*args, **kwargs)


# TorchFunctionMode was renamed in torch 2.x
_DispatchMode = (getattr(torch.utils._python_dispatch, "TorchDispatchMode", None)
                 or torch.utils._python_dispatch.TorchFunctionMode)


def _tensor_entry(value, is_index_op: bool | None):
    """shape/dtype of a torch or lazy tensor operand, or None for anything else."""
    if not hasattr(value, "shape") or not hasattr(value, "dtype"):
        return None
    entry = {"shape": list(value.shape), "dtype": str(value.dtype)}
    if is_index_op and value.dtype in (torch.int32, torch.int64):
        try:
            values = value.flatten().tolist()
        except Exception:
            return entry  # a meta tensor: no values to record
        entry["index"] = values[:_INDEX_CAP]
        if len(values) > _INDEX_CAP:
            entry["index_truncated"] = len(values)
    return entry


class DispatchTrace(_DispatchMode):
    """Record every torch op node: kind, operand shapes, index values, output shape."""

    def __init__(self, rec: Recorder):
        self.rec = rec

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        op = str(func)
        inputs = []
        is_index_op = any(name in op for name in _INDEX_OPS)
        for arg in args:
            if isinstance(arg, (list, tuple)) and any(hasattr(a, "shape") for a in arg):
                for item in arg:  # cat/stack take a list of tensors as one operand
                    entry = _tensor_entry(item, is_index_op)
                    inputs.append(entry if entry is not None else _jsonable(item))
                continue
            entry = _tensor_entry(arg, is_index_op)
            inputs.append(entry if entry is not None else _jsonable(arg))
        out = func(*args, **(kwargs or {}))
        payload = {"op": op, "inputs": inputs, "location": _loc(),
                   "producer": self.rec.current}
        entry = _tensor_entry(out, False)
        if entry is not None:
            payload["out"] = entry
        self.rec.add("op", **payload)
        return out


def install_index(inventory: dict, rec: Recorder) -> None:
    """Serve the converter's tensor index from the inventory: one arange tensor per name,
    materialized on demand, through filter_tensors like the real path."""
    from conversion import ModelBase

    def index_tensors(self, remote_hf_model_id=None):
        tensors = {}
        for name, spec in inventory["tensors"].items():
            tensors[name] = _make_gen(spec, rec)
        for name in list(tensors):
            titem = self.filter_tensors((name, tensors[name]))
            self._source_tensor_names[name] = titem[0] if titem else None
            rec.add("filter", name=name, kept=titem is not None,
                    mapped=titem[0] if titem else None, location=_loc())
            if titem:
                tensors[titem[0]] = tensors.pop(name)
            else:
                del tensors[name]
        return tensors

    ModelBase.index_tensors = index_tensors


def _make_gen(spec: dict, rec: Recorder):
    """An eager arange tensor, not a LazyTorchTensor: lazy evaluation defers each op to
    materialization, which records it at gguf-py/lazy.py instead of the modify_tensors arm that
    produced it. Eager ops fire in place, so every op's file:line is the arm. The converter only
    uses these tensors through LazyTorchTensor.to_eager (which passes eager tensors through) and
    the self.lazy flag (only read on the bypassed index path and the quant dequant paths).

    gen() marks itself as the producer, so the arange/reshape/to it fires are attributable as
    harness materialization (producer "gen") rather than converter behavior -- they fire from
    get_tensors and the FP8-check load(), not only from one place."""
    def gen():
        rec.current = {"producer": "gen"}
        numel = 1
        for dim in spec["shape"]:
            numel *= dim
        dtype = getattr(torch, spec["dtype"].removeprefix("torch."))
        return torch.arange(numel, dtype=torch.float32).reshape(spec["shape"]).to(dtype)
    return gen


def tag_producers(model, rec: Recorder) -> None:
    """Attribute each add_tensor to the region that produced it: the modify_tensors arm (with the
    source tensor name) or generate_extra_tensors."""
    original_modify = model.modify_tensors

    def modify_tensors(data, name, bid):
        rec.current = {"producer": "modify_tensors", "name": name, "bid": bid}
        return original_modify(data, name, bid)

    model.modify_tensors = modify_tensors

    original_extra = model.generate_extra_tensors

    def generate_extra_tensors():
        rec.current = {"producer": "generate_extra_tensors"}
        return original_extra()

    model.generate_extra_tensors = generate_extra_tensors


def install_merge_tracking(model, rec: Recorder) -> None:
    """Record the buffered halves of a shared-input merge. ``_merge_shared_input`` yields nothing
    until both halves arrive, so the trace would otherwise carry only the merged output -- the
    landings' HF sources stay invisible. The idx comes from diffing ``_merge_parts`` across the
    call (the completing call deletes the key; its half is the missing index)."""
    if not getattr(model, "_SHARED_INPUT_MERGES", ()):
        return
    original = model._merge_shared_input
    n_parts = {merged: len(parts) for merged, parts, _ in model._SHARED_INPUT_MERGES}

    def _merge_shared_input(new_name, data, bid):
        # new_name is already the mapped GGUF name; the HF source is what tag_producers recorded
        hf = (rec.current or {}).get("name")
        before = {k: set(v) for k, v in model._merge_parts.items()}
        for item in original(new_name, data, bid):
            yield item
        for key in sorted(set(before) | set(model._merge_parts), key=str):
            b = before.get(key, set())
            a = set(model._merge_parts.get(key, ()))
            added = (a - b) if key in model._merge_parts else (set(range(n_parts[key[1]])) - b)
            for idx in sorted(added):
                rec.add("buffer", name=hf, bid=bid, merged=key[1].name, idx=idx,
                        shape=list(data.shape), location=_loc())

    model._merge_shared_input = _merge_shared_input


def install_backed_tracking(model, rec: Recorder) -> None:
    """Record hash constants read for metadata rather than yielded as weights."""
    original = getattr(model, "_read_hash_constants", None)
    if original is None:
        return

    def read(suffix):
        for name in model.model_tensors:
            if name.endswith(suffix):
                rec.add("backed", name=name, suffix=suffix, location=_loc())
        return original(suffix)

    model._read_hash_constants = read


def install_mtp_tracking(model, rec: Recorder) -> None:
    """Record the order in which the two MTP input projections are popped for a cat."""
    if not hasattr(model, "_mtp_fc"):
        return

    class TrackedFC(dict):
        def pop(self, key, *args):
            rec.add("mtp_fc_pop", key=key, producer=rec.current, location=_loc())
            return super().pop(key, *args)

    model._mtp_fc = TrackedFC(model._mtp_fc)


def run(dir_model: Path, outtype: str, arch_override: str | None, rec: Recorder) -> dict:
    """The instrumented converter run. Returns ``{"arch", "merges", "tensor_names"}``: the GGUF
    arch string, the class's ``_SHARED_INPUT_MERGES`` (enum names, for the compiler's SPLIT
    entry), and gguf-py's MODEL_TENSOR -> name templates."""
    setup_paths()
    import gguf
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class

    inventory = json.loads((dir_model / "ggufgen_inventory.json").read_text())
    install_writer_hooks(gguf, rec)
    install_index(inventory, rec)

    hparams = ModelBase.load_hparams(dir_model, False)
    arch = arch_override or get_model_architecture(hparams, ModelType.TEXT)
    model_class = get_model_class(arch)
    gguf_arch = gguf.MODEL_ARCH_NAMES[model_class.model_arch]
    rec.add("arch", arch=arch, gguf_arch=gguf_arch, overridden=arch_override is not None)
    if getattr(model_class, "supports_mtp_export", False) \
            and not any(name.startswith("mtp.") for name in inventory["tensors"]):
        # the synthetic checkpoint carries no MTP head; the converter rejects the mismatch
        model_class.no_mtp = True
        rec.add("note", note="no MTP tensors in the synthetic checkpoint; ran with no_mtp")

    ftype = getattr(gguf.LlamaFileType, FTYPES[outtype])
    with torch.inference_mode():
        model = model_class(dir_model, ftype, dir_model / "ggufgen-trace.gguf")
        model.hparams = TrackedDict(model.hparams, rec)
        tag_producers(model, rec)
        install_merge_tracking(model, rec)
        install_backed_tracking(model, rec)
        install_mtp_tracking(model, rec)
        with DispatchTrace(rec):
            model.write()
    merges = [(m.name, [p.name for p in parts], bool(linear_only))
              for m, parts, linear_only in getattr(model_class, "_SHARED_INPUT_MERGES", ())]
    return {"arch": gguf_arch, "merges": merges,
            "tensor_names": {k.name: v for k, v in gguf.TENSOR_NAMES.items()}}