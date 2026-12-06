"""The contract: what a model is, known without loading it.

Both format plugins fill the same dataclasses and everything past this point reads only these
fields. A field belongs here only if it is derivable from the file -- limits, budgets and
thresholds are the caller's, so they stay out.

Architecture-specific knowledge lives in ``flow/formats/<format>/models/<arch>.py``; this module
only names the result.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Slice:
    """One tensor stacked inside another: its bytes are a run of the stacked tensor's rows, cut
    along the row axis, and it lands where its own name lands."""

    name: str                                 # the name the layout pass sees it under
    target: str                               # its path in the model tree
    ops: tuple = ()                           # the layout ops its own name carries
    rows: int = 0                             # how many rows it takes, from the front of the stack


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
    tokenizer: object = None                  # built by flow.tokenizer, None if it cannot build
    on_disk_bytes: int = 0
    resident_bytes: int = 0                   # what has to be in memory to run
    streamable_bytes: int = 0                 # what can live on SSD instead
    streamed: list = field(default_factory=list)   # the names that could go to a store
    stream_kinds: dict = field(default_factory=dict)  # name -> the budget it answers to
    supported: bool = False
    gaps: list = field(default_factory=list)  # what would stop `flow run` today
    notes: list = field(default_factory=list)  # anything flow patched or guessed
    mtp: dict = field(default_factory=dict)   # {"names": [...], "bytes": N} -- the file's MTP block

    def summary(self) -> dict:
        """Headline numbers from the config, looking through a nested ``text_config`` for the
        keys a multimodal wrapper keeps there."""
        nested = self.config.get("text_config") or {}
        if not isinstance(nested, dict):
            nested = {}

        def num(*keys):
            for key in keys:
                value = self.config.get(key) or nested.get(key)
                if value is not None and not isinstance(value, (list, dict)):
                    return value
            return None

        return {"layers": num("num_hidden_layers"), "hidden": num("hidden_size"),
                "vocab": num("vocab_size"), "experts": num("num_experts") or 0,
                "experts_per_token": num("num_experts_per_tok", "num_experts_per_token") or 0,
                "ctx": num("max_position_embeddings", "context_length", "model_max_length")}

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
        nested = self.config.get("text_config") or {}
        get = lambda key: self.config.get(key) if self.config.get(key) is not None \
            else nested.get(key)
        heads = get("num_key_value_heads") or get("num_attention_heads") or 1
        return int(heads), int(get("head_dim") or (get("hidden_size") or 0) // heads)

    def kv_state_bytes(self) -> int:
        """The constant the hybrid layers hold: each non-per-token layer's recurrent state and its
        conv window, at f32 -- mlx quantizes the attention cache, not these. Config-derived and
        generic; a model without them reports 0."""
        types = self.config.get("layer_types") or []
        n = len(types) - types.count("full_attention")
        if not n:
            return 0
        c, nested = self.config, self.config.get("text_config") or {}
        get = lambda key, d=0: c.get(key) if c.get(key) is not None else nested.get(key, d)
        heads = get("linear_num_value_heads")
        # one layer's recurrent state is a heads x key x value matrix; its conv window is
        # (kernel - 1) rows of the projected key+value+gate width
        state = heads * get("linear_key_head_dim") * get("linear_value_head_dim")
        conv = max(get("linear_conv_kernel_dim", 1) - 1, 0) * \
            (2 * get("linear_num_key_heads") * get("linear_key_head_dim")
             + heads * get("linear_value_head_dim"))
        return n * (state + conv) * 4

    def kv_bytes_per_token(self, k: str = "f16", v: str = "f16") -> int:
        """What one cached token costs, at a (K, V) dtype pair. Names go through :mod:`flow.ops`:
        a codec there, an element size here."""
        from . import ops
        heads, head = self.kv_shape()
        row = {"f32": "float32", "f16": "float16", "bf16": "bfloat16",
               "q8": "q8_0", "q4": "q4_0"}
        per_layer = heads * (ops.bytes_per_row(row.get(k, k), head)
                             + ops.bytes_per_row(row.get(v, v), head))
        return self.kv_layers() * per_layer

    def top_k(self) -> int:
        """Experts one call routes -- the floor a cache is clamped up to is two calls' worth."""
        return int(self.summary()["experts_per_token"] or 1)

    def codec_histogram(self) -> dict:
        counts: dict[str, int] = {}
        for ref in self.tensors.values():
            counts[ref.dtype] = counts.get(ref.dtype, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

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
                "tensors": {name: {**vars(ref), "shape": list(ref.shape),
                                   "slices": [vars(s) for s in ref.slices]}
                            for name, ref in self.tensors.items()},
                "kv": {f"{k}/{v}": self.kv_bytes_per_token(k, v)
                       for k, v in (("f16", "f16"), ("q8", "q8"), ("q8", "q4"), ("q4", "q4"))},
                "tokenizer": tok,
                "on_disk_bytes": self.on_disk_bytes, "resident_bytes": self.resident_bytes,
                "streamable_bytes": self.streamable_bytes, "streamed": list(self.streamed),
                "stream_kinds": dict(self.stream_kinds),
                "supported": self.supported, "gaps": list(self.gaps), "notes": list(self.notes),
                "summary": self.summary()}


@dataclass
class Model:
    """A loaded model, ready to run: the tree, its weights, the tokenizer, and the stores behind the
    tensors that live on SSD -- ``{kind: store}``, empty when everything is resident."""

    spec: ModelSpec
    model: object = None
    tokenizer: object = None
    stores: dict = field(default_factory=dict)
    keep: object = None                  # what the weights' views look at: the loader's dicts
    drafter: object = None               # the MTP drafter, when --mtp resolved to one
    drafter_kind: str = "mtp"
    drafter_keep: object = None          # what the drafter's weights look at
