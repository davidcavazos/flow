"""The model spec: what a model is, known without loading it -- the canonical, format-agnostic
intermediate representation.

Both format frontends fill the same dataclasses and everything past this point reads only these
fields. A field belongs here only if it is derivable from the file -- limits, budgets and
thresholds are the caller's, so they stay out; those live in :mod:`flow.settings` and
:mod:`flow.plan`.

The spec is data: pure queries (sizes, KV arithmetic, summaries) and two surfaces --
``to_dict``/``from_dict`` for JSON, ``__str__`` for the human report. Architecture-specific
knowledge lives in ``flow/formats/<format>/models/<arch>.py``; this module only names the result.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Slice:
    """One tensor stacked inside another: its bytes are a run of the stacked tensor's rows, cut
    along the row axis, and it lands where its own name lands."""

    name: str                                 # the name the layout pass sees it under
    target: str                               # its path in the model tree
    ops: tuple = ()                           # the layout ops its own name carries
    rows: int = 0                             # how many rows it takes, from the front of the stack

    def to_dict(self) -> dict:
        return {"name": self.name, "target": self.target, "ops": list(self.ops), "rows": self.rows}

    @classmethod
    def from_dict(cls, data: dict) -> "Slice":
        return cls(name=data["name"], target=data["target"], ops=tuple(data.get("ops", ())),
                   rows=data.get("rows", 0))


@dataclass
class TensorRef:
    """One tensor as the file describes it: where its bytes are, and where they land in the tree."""

    name: str                                 # name as the file writes it
    file: str                                 # the file it lives in (a split checkpoint has >1)
    offset: int                               # bytes from the start of that file
    nbytes: int                               # wire bytes for the whole tensor
    shape: tuple                              # logical shape, outermost first
    dtype: str                                # ggml codec name, or a native dtype
    target: str = ""                          # its path in the model tree ("" = name passes through)
    ops: tuple = ()                           # layout ops the loader runs on it, in order
    slices: tuple = ()                        # the tensors stacked inside it, in stack order

    def to_dict(self) -> dict:
        return {**vars(self), "shape": list(self.shape), "ops": list(self.ops),
                "slices": [s.to_dict() for s in self.slices]}

    @classmethod
    def from_dict(cls, data: dict) -> "TensorRef":
        data = dict(data)
        data["shape"] = tuple(data["shape"])
        data["ops"] = tuple(data.get("ops", ()))
        data["slices"] = tuple(Slice.from_dict(s) for s in data.get("slices", ()))
        return cls(**data)


@dataclass
class ModelSpec:
    """The whole picture, from the file alone."""

    path: Path
    format: str = ""                          # "gguf" | "mlx"
    files: list = field(default_factory=list)         # every file of a split checkpoint
    arch: str = ""                            # the format's name for the architecture
    model_type: str = ""                      # the mlx-vlm module that would serve it
    metadata: dict = field(default_factory=dict)      # what the file itself states
    config: dict = field(default_factory=dict)        # the HF-style config the file describes
    tensors: dict = field(default_factory=dict)       # name -> TensorRef
    tokenizer: object = None                  # built by the frontend, None if it cannot build
    on_disk_bytes: int = 0
    resident_bytes: int = 0                   # what has to be in memory to run
    streamable_bytes: int = 0                 # what can live on SSD instead
    streamed: list = field(default_factory=list)   # the names that could go to a store
    stream_kinds: dict = field(default_factory=dict)  # name -> the budget it answers to
    resident_kinds: dict = field(default_factory=dict)  # name -> the kind a store could not serve
    supported: bool = False
    gaps: list = field(default_factory=list)  # what would stop `flow run` today
    notes: list = field(default_factory=list)  # anything flow patched or guessed
    mtp: dict = field(default_factory=dict)   # {"names": [...], "bytes": N} -- the file's MTP block
    checkpoints: bool = True                  # whether the prefix cache can serve this model
    checkpoint_close: str = ""                # the marker its template ends a turn with
    vision: dict = field(default_factory=dict)  # {"names": [...], "bytes": N, "path": mmproj} -- the file's vision tower

    # -- pure queries -------------------------------------------------------------

    def _list(self, key) -> list:
        """A config key whose value is a list, looking through a nested ``text_config``. ``_cfg``
        skips lists, so a key like ``layer_types`` -- which a multimodal wrapper keeps in the text
        config -- has to be read here or it reads as empty and the model looks dense."""
        for source in (self.config, self.config.get("text_config")):
            value = (source or {}).get(key)
            if isinstance(value, list):
                return value
        return []

    def _cfg(self, key, default=None):
        """A config key, looking through a nested ``text_config`` for the keys a multimodal wrapper
        keeps there. List and dict values are skipped -- they are not numbers."""
        value = self.config.get(key)
        if value is None or isinstance(value, (list, dict)):
            nested = self.config.get("text_config")
            nested = nested.get(key) if isinstance(nested, dict) else None
            value = nested if nested is not None and not isinstance(nested, (list, dict)) else None
        return default if value is None else value

    def summary(self) -> dict:
        """Headline numbers from the config."""
        return {"layers": self._cfg("num_hidden_layers"), "hidden": self._cfg("hidden_size"),
                "vocab": self._cfg("vocab_size"), "experts": self._cfg("num_experts") or 0,
                "experts_per_token": self._cfg("num_experts_per_tok")
                or self._cfg("num_experts_per_token") or 0,
                "ctx": self._cfg("max_position_embeddings")
                or self._cfg("context_length") or self._cfg("model_max_length")}

    def max_context(self) -> int:
        return self.summary().get('ctx')

    # the KV cache combos worth quoting: f16 and the quantizations that are common, as (K, V)
    KV_COMBOS = (("f32", "f32"), ("f16", "f16"), ("q8", "q8"), ("q8", "q4"), ("q4", "q4"))
    # mlx's quantized KV widths, by bits -- anything else stays at the cache's own width
    KV_BITS = {4: "q4_0", 8: "q8_0", 16: "float16", 32: "float32"}

    def kv_dtype(self, bits) -> str:
        """The cache dtype a bits setting asks for, as a name :meth:`kv_bytes_per_token` takes."""
        return self.KV_BITS.get(int(bits) if bits is not None else 16, "float16")

    def kv_layers(self) -> int:
        """The layers that keep a per-token cache. A hybrid model's linear-attention layers hold a
        constant-size state, so they cost nothing per token."""
        types = self.config.get("layer_types") or []
        return types.count("full_attention") if types else int(self.summary()["layers"] or 0)

    def kv_shape(self) -> tuple:
        """(kv heads, head size) -- the shape one layer's K (or V) holds for one token."""
        heads = self._cfg("num_key_value_heads") or self._cfg("num_attention_heads") or 1
        return int(heads), int(self._cfg("head_dim") or (self._cfg("hidden_size") or 0) // heads)

    def kv_state_bytes(self) -> int:
        """The constant the hybrid layers hold: each non-per-token layer's recurrent state and its
        conv window, at f32 -- mlx quantizes the attention cache, not these. Config-derived and
        generic; a model without them reports 0."""
        types = self._list("layer_types")
        n = len(types) - types.count("full_attention")
        if not n:
            return 0
        get = lambda key, d=0: self._cfg(key, d)
        heads = get("linear_num_value_heads")
        # one layer's recurrent state is a heads x key x value matrix; its conv window is
        # (kernel - 1) rows of the projected key+value+gate width
        state = heads * get("linear_key_head_dim") * get("linear_value_head_dim")
        conv = max(get("linear_conv_kernel_dim", 1) - 1, 0) * \
            (2 * get("linear_num_key_heads") * get("linear_key_head_dim")
             + heads * get("linear_value_head_dim"))
        return n * (state + conv) * 4

    def kv_bytes_per_token(self, k: str = "f16", v: str = "f16") -> int:
        """What one cached token costs, at a (K, V) dtype pair. Names go through the codec table:
        a codec there, an element size here."""
        from .runtime import ops
        heads, head = self.kv_shape()
        row = {"q8": "q8_0", "q4": "q4_0"}    # the short quant names; native ones pass through
        per_layer = heads * (ops.bytes_per_row(row.get(k, k), head)
                             + ops.bytes_per_row(row.get(v, v), head))
        return self.kv_layers() * per_layer

    def top_k(self) -> int:
        """Experts one call routes -- the floor a cache is clamped up to is two calls' worth."""
        return int(self.summary()["experts_per_token"] or 1)

    def plan_streams(self) -> dict:
        """What the model could stream: ``{tensor name: kind}``, decided format-agnostically
        (:func:`flow.runtime.partition.detect`) off the canonical names and the config, and keyed
        by the file's own names -- where the store looks up the bytes. The plan carries no
        format-specific knowledge: the canonical -> format-specific mapping is ``TensorRef``."""
        from .runtime import partition
        return partition.detect(self)

    def quantized(self) -> bool:
        """The checkpoint carries quantized weights: a config quantization block (mlx packs its
        codec there; a gguf states its codecs per tensor, so this is mlx's half of the gate)."""
        return bool(self.config.get("quantization") or self.config.get("quantization_config"))

    def stream_eligible(self, ref) -> bool:
        """Whether one tensor's bytes can live in a store: a codec tensor (the store hands the
        gather kernels the file's own bytes), or part of a quantized checkpoint -- mlx's packed
        weights are u32 with the codec spelled in the config, not in the dtype."""
        from mlx_kquant.codec_geometry import CODEC_GEOMETRY
        return ref.dtype in CODEC_GEOMETRY or self.quantized()

    def plan(self, settings=None):
        """The run plan: what loading would cost, whether it fits, and the args to run with.
        Pure -- nothing is loaded; :meth:`flow.plan.ModelPlan.load` is where that happens."""
        from .plan import build
        return build(self, settings)

    def explain(self) -> str:
        """What the model is, settings-agnostic: identity, shape, disk size, and the minimum
        memory a run needs -- the resident set plus the smallest each cache can be and still
        route a call."""
        from . import log
        from .runtime import stream
        from .settings import Settings
        from .util import human_bytes, human_count
        s = self.summary()
        name = self.metadata.get("general.name") or self.arch or self.path.stem
        out = [log.line("model", f"{name} ({self.format})"),
               f"        {s['layers']} layers, hidden {s['hidden']}, "
               f"vocab {human_count(s['vocab'])}"]
        if s["experts"]:
            out.append(f"        {s['experts']} experts x {s['experts_per_token']}/token")
        if s["ctx"]:
            out[-1] += f", context limit {human_count(s['ctx'])}"
        floors = stream.minimum(self, Settings().to_dict())
        parts = [f"{human_bytes(self.resident_bytes)} resident"]
        parts += [f"{human_bytes(floors[k])} {k}" for k in sorted(floors)]
        out.append(log.line("weights", f"{human_bytes(self.on_disk_bytes)} on disk, "
                                       f"{human_bytes(self.resident_bytes + sum(floors.values()))} "
                                       f"minimum to load"))
        out.append("        " + " + ".join(parts))
        return "\n".join(out)

    def codec_histogram(self) -> dict:
        counts: dict[str, int] = {}
        for ref in self.tensors.values():
            counts[ref.dtype] = counts.get(ref.dtype, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    # -- serialization ------------------------------------------------------------

    def to_dict(self) -> dict:
        """JSON-safe: the tokenizer is a live object, so it is described, not copied."""
        tok = None
        if self.tokenizer is not None:
            tok = {"type": self.tokenizer.type, "vocab_size": self.tokenizer.vocab_size,
                   "chat_template": bool(self.tokenizer.chat_template),
                   "special_token_ids": dict(self.tokenizer.special_token_ids)}
        return {"path": str(self.path), "format": self.format,
                "files": [str(p) for p in self.files], "arch": self.arch,
                "model_type": self.model_type, "metadata": dict(self.metadata),
                "config": dict(self.config),
                "tensors": {name: ref.to_dict() for name, ref in self.tensors.items()},
                "kv": {f"{k}/{v}": self.kv_bytes_per_token(k, v) for k, v in self.KV_COMBOS},
                "tokenizer": tok,
                "on_disk_bytes": self.on_disk_bytes, "resident_bytes": self.resident_bytes,
                "streamable_bytes": self.streamable_bytes, "streamed": list(self.streamed),
                "stream_kinds": dict(self.stream_kinds),
                "supported": self.supported, "gaps": list(self.gaps), "notes": list(self.notes),
                "vision": dict(self.vision), "summary": self.summary(),
                "checkpoints": self.checkpoints, "checkpoint_close": self.checkpoint_close}

    @classmethod
    def from_dict(cls, data: dict) -> "ModelSpec":
        """The inverse of :meth:`to_dict`. The tokenizer is described, not carried -- a spec read
        back from JSON has none, and :meth:`flow.engine.Model.load` says so."""
        data = dict(data)
        data["path"] = Path(data["path"])
        data["files"] = [Path(p) for p in data.get("files", [])]
        data["tensors"] = {name: TensorRef.from_dict(t)
                           for name, t in data.get("tensors", {}).items()}
        data.pop("kv", None)
        data.pop("tokenizer", None)
        data.pop("summary", None)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    # -- the human report -----------------------------------------------------------

    def __str__(self) -> str:
        """What ``flow inspect`` prints: the file's facts, the KV arithmetic, the cache floors,
        and the support verdict. Widths and labels are the CLI's contract -- tests read them."""
        from .runtime import stream
        from .settings import Settings
        from .util import human_bytes

        width = 12
        line = lambda label, value: f"{label:>{width}}  {value}"
        s, tok = self.summary(), self.tokenizer
        out = [line("path", self.path),
               line("files", ", ".join(p.name for p in self.files)),
               line("format", self.format),
               line("architecture", self.arch or "-"),
               line("mlx-vlm", f"mlx_vlm.models.{self.model_type}" if self.model_type else "-"),
               line("model", f"{s['layers']} layers, hidden {s['hidden']}, vocab {s['vocab']}, "
                             f"{s['experts']} experts x {s['experts_per_token']}/token, "
                             f"ctx {s['ctx']}"),
               line("tokenizer", f"{tok.type}, vocab {tok.vocab_size}, chat template "
                    f"{'yes' if tok.chat_template else 'no'}" if tok else "-"),
               line("tensors", f"{len(self.tensors)}: " + ", ".join(
                   f"{c} x{n}" for c, n in self.codec_histogram().items())),
               line("on disk", f"{human_bytes(self.on_disk_bytes)} -- resident "
                               f"{human_bytes(self.resident_bytes)}, streamable "
                               f"{human_bytes(self.streamable_bytes)}")]
        if self.vision:
            out.append(line("vision", f"{len(self.vision.get('names', []))} tensors, "
                           f"{human_bytes(self.vision.get('bytes', 0))}"))
        out += self._kv_lines(line, human_bytes)
        out += self._cache_lines(line, human_bytes, stream, Settings())
        out += [line(*note.partition(": ")[::2]) if ": " in note else line(note, "")
                for note in self.notes]
        out.append(line("supported", "yes" if self.supported else "NO"))
        out += [f"{'':>{width}}  - {gap}" for gap in self.gaps]
        return "\n".join(out)

    def _kv_lines(self, line, human_bytes) -> list:
        """What the cache costs, from the config: per token at each dtype pair worth quoting, the
        constant the hybrid layers hold, and the whole context at the model's own length. The
        per-token number counts the per-token layers only -- a hybrid layer's state is the
        constant, not per token."""
        if not self.kv_layers():
            return []
        heads, head = self.kv_shape()
        out = [line("kv/token", " | ".join(
            f"{k}/{v} {human_bytes(self.kv_bytes_per_token(k, v))}" for k, v in self.KV_COMBOS)
            + f" -- {self.kv_layers()} per-token layers, {heads} kv heads x {head}")]
        state = self.kv_state_bytes()
        if state:
            out.append(line("kv state", f"{human_bytes(state)} f32 -- the hybrid layers, "
                                        "not per token"))
        ctx = self.summary()["ctx"]
        if ctx:
            out.append(line(f"kv @ {ctx}", " | ".join(
                f"{k}/{v} {human_bytes(self.kv_bytes_per_token(k, v) * ctx + state)}"
                for k, v in self.KV_COMBOS)))
        return out

    def _cache_lines(self, line, human_bytes, stream, settings) -> list:
        """Per kind: the floor a budget is clamped up to -- the least a run can ask for and still
        route a call -- and the size of the streamable set, which is what a cache costs once the
        budget covers it."""
        if not self.stream_kinds:
            return []
        sizes, floors = stream.sizes(self), stream.minimum(self, settings.to_dict())
        return [line("caches", " + ".join(f"{k} {human_bytes(floors[k])} floor to "
                                          f"{human_bytes(sizes[k])}" for k in sorted(sizes))),
                line("min memory", f"{human_bytes(self.resident_bytes + sum(floors.values()))}"
                                   f" -- resident {human_bytes(self.resident_bytes)} "
                                   f"+ the floors")]