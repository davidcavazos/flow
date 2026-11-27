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
    streamed: list = field(default_factory=list)   # the names flow would put in the store
    supported: bool = False
    gaps: list = field(default_factory=list)  # what would stop `flow run` today
    notes: list = field(default_factory=list)  # anything flow patched or guessed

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
                "tensors": {name: {**vars(ref), "shape": list(ref.shape)}
                            for name, ref in self.tensors.items()},
                "tokenizer": tok,
                "on_disk_bytes": self.on_disk_bytes, "resident_bytes": self.resident_bytes,
                "streamable_bytes": self.streamable_bytes, "streamed": list(self.streamed),
                "supported": self.supported, "gaps": list(self.gaps), "notes": list(self.notes),
                "summary": self.summary()}


@dataclass
class Model:
    """A loaded model, ready to run: the tree, its weights, the tokenizer, and the store behind the
    tensors that did not fit (None when everything did)."""

    spec: ModelSpec
    model: object = None
    tokenizer: object = None
    store: object = None
    keep: object = None                  # what the weights' views look at: the loader's dicts
