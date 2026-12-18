"""Settings: one dataclass, one resolution chain, no loose dicts.

The chain, highest precedence first: **request > ``[models.NAME]`` > ``[flow]`` top-level >
model metadata > flow defaults**. ``None`` on a field means "no opinion" -- for generation knobs
that is mlx-vlm's own answer (the model's ``generation_config``, the chat template's default);
for ``memory_limit_gb`` it is "no limit".

The dataclass is also the CLI's flag table (``flow.cli`` builds one flag per field) and the
JSON surface (``to_dict``/``from_dict``), so the three cannot drift.
"""

import sys
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Optional, get_args, get_origin

CONFIG_PATH = Path("~/.flow/config.toml").expanduser()

# one line per field, for --help; a field missing here is a bug, not a style choice
HELP = {
    "memory_limit_gb": "the hard memory limit for all loaded models, in GB (None = no limit)",
    "memory_limit_headroom_mb": "slack added on top of the limit when setting MLX's memory limit, in "
                                "MB; MLX needs room for its own buffers and caches, and running "
                                "exactly at the limit makes it free them before every compute",
    "memory_budget_gb": "per-model allocation budget, in GB; None = memory_limit_gb, capped at the "
                        "limit; in serve each loaded model gets its own budget",
    "max_expert_cache_gb": "the most the expert cache may grow to, in GB; None = as much as the "
                           "budget allows (it shrinks as the context grows)",
    "pool_block_size_mb": "the expert/context pool's shrink block, in MB",
    "ngram_cache_gb": "the n-gram table's cache, in GB",
    "min_slots": "smallest routable expert set, in slots",
    "context_size": "context size (kv cache), tokens; None = as much as the budget allows",
    "max_tokens": "tokens to generate",
    "prefill_batch_size": "tokens per prefill chunk; None = as large as the budget allows",
    "cache_for_prefill": "the expert cache during prefill: auto (drop it only when the wider chunk "
                         "pays for the rebuild) | keep | drop -- prefill routes near-uniformly, so "
                         "the cache serves it barely at all, and its memory is what a wide chunk "
                         "needs",
    "expert_cache_cycles": "token cycles of experts the cache holds when it is rebuilt after a "
                           "prefill; below one cycle it evicts what it is about to read",
    "expert_cache_share": "the share of the expert/context pool's room the expert cache takes, 0-1; "
                          "the prefill chunk takes the rest. Decode is nearly flat across the cache "
                          "size (+13-25%% over an 8x range) and prefill is steep (-45 to -70%%), so "
                          "lower favours prefill and higher favours decode",
    "prefill_read_ahead": "expert reads kept in flight during prefill (0 = synchronous); a deeper "
                          "pipeline hides more SSD latency behind compute -- measure for your box",
    "seed": "rng seed",
    "temperature": "sampling temperature (0 = greedy)",
    "top_p": "nucleus sampling",
    "top_k": "top-k sampling",
    "min_p": "min-p sampling",
    "kv_bits": "KV cache bits: 4, 8, 16 (16 = unquantized)",
    "kv_group_size": "KV quantization group size",
    "quantized_kv_start": "where the quantized KV starts",
    "mtp": "MTP speculative decoding: auto | on | off | PATH to an MTP file",
    "mtp_drafts": "MTP drafts per round, besides the bonus token",
    "vision": "vision tower: auto | on | off | PATH to an mmproj file",
    "checkpoints": "turn checkpoints kept in memory for the conversation to rewind to",
    "checkpoints_interval": "tokens between prefix-cache checkpoints",
    "checkpoints_disk_gb": "the disk tier's cap, 0 turns it off",
    "checkpoints_dir": "where the disk tier lives",
    "checkpoints_system_prompt": "keep the shared system-prompt checkpoint on disk",
    "threads": "store read lanes",
    "coalesce_reads": "merge contiguous expert misses into one read; off, every miss is its own "
                      "preadv on its own lane, which measures faster -- the lanes are the depth",
    "store_cache": "let the OS page cache serve streamed reads; the arena stays the primary cache",
    "store_readahead": "enable kernel readahead for streamed reads",
    "logging_level": "how much the engine reports: none | error | warning | info | debug",
    "metrics": "the full cache line -- absolute read bytes, read rate, evictions, misses per "
               "token, sync count and arena fit; the default line carries the bottleneck only",
    "enable_thinking": "ask the template for a thinking block",
    "thinking_mode": "enabled | disabled | adaptive",
    "reasoning_effort": "the thinking level to hand the template",
    "thinking_budget": "thinking tokens before the end marker is forced",
    "preserve_thinking": "keep earlier thinking blocks in the history",
}


@dataclass
class Settings:
    """Everything a run can be told, with flow's defaults as the field defaults."""

    # memory budgets -- GB, because that is how a box is quoted
    memory_limit_gb: Optional[float] = 16.0
    # slack over the budget for MLX's own buffers/caches; the budget itself stays the allocation
    # limit. Too little and MLX frees its caches before every compute: a prefill's transient
    # buffers put active memory over the limit, and decode pays for every allocation after it.
    memory_limit_headroom_mb: int = 1024
    # per-model allocation budget; None = the limit, capped at it
    memory_budget_gb: Optional[float] = None
    max_expert_cache_gb: Optional[float] = None
    pool_block_size_mb: float = 256.0
    ngram_cache_gb: float = 0.0
    min_slots: int = 16
    # generation
    context_size: Optional[int] = None
    max_tokens: int = 65768
    prefill_read_ahead: int = 4
    prefill_batch_size: Optional[int] = None
    # the expert cache's part in a prefill: its memory is what a wide chunk needs, and decode is
    # what the cache is for
    cache_for_prefill: str = "auto"
    expert_cache_cycles: float = 1.0
    # the cache/chunk split of the pool's room: measured, prefill is ~3x more sensitive to it than
    # decode, so the balanced point sits well below half
    expert_cache_share: float = 0.4
    seed: Optional[int] = 0
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    # kv cache
    kv_bits: Optional[int] = 8
    kv_group_size: Optional[int] = 64
    quantized_kv_start: Optional[int] = 0
    # mtp speculative decoding, and the vision tower beside it
    mtp: str = "auto"
    mtp_drafts: int = 2
    vision: str = "auto"
    # prefix-cache checkpoints
    checkpoints: int = 5
    checkpoints_interval: int = 2048
    checkpoints_disk_gb: float = 0.0
    checkpoints_dir: str = "~/.flow/checkpoints/"
    checkpoints_system_prompt: bool = True
    # store read knobs
    threads: int = 8
    coalesce_reads: bool = False
    store_cache: bool = True        # OS page cache (UBC) as a second tier under the arena
    store_readahead: bool = False   # kernel readahead for streamed reads
    # reporting
    logging_level: str = "info"
    metrics: bool = False
    # thinking: the chat template reads these; None is the model's own default
    enable_thinking: Optional[bool] = None
    thinking_mode: Optional[str] = None
    reasoning_effort: Optional[str] = None
    thinking_budget: Optional[int] = None
    preserve_thinking: Optional[bool] = None

    # the thinking settings the chat template reads, in template order
    TEMPLATE = ("enable_thinking", "thinking_mode", "reasoning_effort", "preserve_thinking")

    def budget_gb(self) -> Optional[float]:
        """The allocation budget: ``memory_budget_gb`` if set, capped at the limit; else the limit."""
        if self.memory_budget_gb is None:
            return self.memory_limit_gb
        if self.memory_limit_gb is None:
            return self.memory_budget_gb
        return min(self.memory_budget_gb, self.memory_limit_gb)

    def merged(self, **overrides) -> "Settings":
        """A copy with the overrides applied -- a new object, never a mutation. ``None`` overrides
        are skipped: a caller that did not set a knob does not erase one from a lower layer."""
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        return cls(**_known(cls, data))


def mlx_limit(limit_bytes, headroom_mb):
    """The memory limit to hand MLX: the allocation budget plus the headroom MLX needs for its own
    buffers and caches. Running exactly at the budget makes MLX free caches before every compute;
    the headroom buys it slack. The budget itself stays what allocations are measured against.
    ``None`` when there is no budget -- MLX then manages itself."""
    if not limit_bytes:
        return None
    return int(limit_bytes + (headroom_mb or 0) * 1e6)

    def __str__(self) -> str:
        """The non-default settings, one ``key = value`` per line -- what the CLI shows."""
        defaults = Settings()
        return "\n".join(f"{name} = {value!r}" for name, value in self.to_dict().items()
                         if value != getattr(defaults, name))


def _known(cls, data: dict) -> dict:
    """The data's keys this dataclass knows -- an unknown key is a typo, and it says so."""
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(unknown)}; known: {', '.join(sorted(names))}")
    return {k: v for k, v in data.items() if k in names}


def resolve(request: Optional[dict] = None, config_path=None,
            model: Optional[str] = None) -> Settings:
    """The chain: request > ``[models.NAME]`` > ``[flow]`` top-level > flow defaults.

    ``request`` wins only where it set something (``None`` means "did not ask"). ``model`` names
    the ``[models.NAME]`` table to read; without it, only the top-level settings apply."""
    data = read_config(config_path)
    layered = {k: v for k, v in data.items() if not isinstance(v, dict)}
    entry = data.get("models", {}).get(model or "", {})
    layered.update({k: v for k, v in entry.items() if k != "model_path"})
    layered.update({k: v for k, v in (request or {}).items() if v is not None})
    return Settings.from_dict(layered)


def read_config(config_path=None) -> dict:
    """The config file's keys, or ``{}`` when there is no file."""
    path = Path(config_path or CONFIG_PATH).expanduser()
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def models(config_path=None) -> dict:
    """The ``[models]`` table: ``{alias: {model_path: ..., ...}}``."""
    return read_config(config_path).get("models", {})


def model_path(name: str, config_path=None) -> Path:
    """A path, or the ``model_path`` the config's ``[models]`` table gives this name."""
    entry = models(config_path).get(str(name), {})
    raw = entry.get("model_path", name)
    path = Path(str(raw)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist" + (f" (alias {name!r})" if entry else ""))
    return path


# -- the CLI's flag table: one flag per field, built from the dataclass -------------------------

def add_flags(parser, name="--"):
    """Add every setting as a flag. A bool is spelled after its default: one that defaults on is
    turned off by ``--no-<name>``, one that defaults off by ``--<name>``; an unset flag leaves the
    default -- and the config under it -- in charge."""
    for f in fields(Settings):
        dashed, kind = f.name.replace("_", "-"), _flag_type(f)
        if kind is bool:
            if f.default is True:
                parser.add_argument("--no-" + dashed, dest=f.name, action="store_const",
                                    const=False, default=None, help="disable: " + HELP[f.name])
            else:
                parser.add_argument(name + dashed, action="store_true", default=None,
                                    help=HELP[f.name])
        else:
            parser.add_argument(name + dashed, type=kind, default=None, help=HELP[f.name])
    # the old spelling of --temperature still works
    parser.add_argument("--temp", dest="temperature", type=float, default=None,
                        help="sampling temperature (0 = greedy)")
    return parser


def typed(args) -> dict:
    """What was typed on the command line -- only what is set, so the config under it still counts."""
    return {f.name: getattr(args, f.name, None) for f in fields(Settings)
            if getattr(args, f.name, None) is not None}


def _flag_type(f):
    """The argparse type for a field: the concrete type behind ``Optional[X]``."""
    t = f.type
    if isinstance(t, str):
        t = eval(t, {**vars(sys.modules[__name__]), "Optional": Optional})
    if get_origin(t) is not None:
        t = next(a for a in get_args(t) if a is not type(None))
    return t