"""``~/.flow/config.toml``: the model aliases, and the settings ``flow run`` uses.

A name on the command line is a path, unless the config's ``[models]`` table names it.
"""

import os
import tomllib
from pathlib import Path

PATH = Path(os.environ.get("FLOW_CONFIG", "~/.flow/config.toml")).expanduser()


def file_for(path=None) -> Path:
    """The config file to read: the caller's, or this module's."""
    return Path(path).expanduser() if path else PATH

# the run settings, overridable per call; the budgets are in GB because that is how a box is quoted
DEFAULTS = {"memory_limit_gb": 16, "expert_cache_gb": 2.0, "ngram_cache_gb": 0.0,
            # None means no opinion: the model's own generation_config, or the default its chat
            # template carries, answers for these
            "temperature": None, "top_p": None, "top_k": None, "min_p": None, "seed": 0,
            "enable_thinking": None, "thinking_mode": None, "reasoning_effort": None,
            "thinking_budget": None, "preserve_thinking": None,
            "ctx_size": 1024, "max_tokens": 65768, "threads": 8, "min_slots": 16,
            # store read knobs: coalesce contiguous misses into one preadv (on by default -- it is
            # free and byte-identical), and keep the streaming reads out of the page cache (off: the
            # page cache helps; the resident weights are mmap views and the streamed reads share it)
            "coalesce_reads": True, "store_nocache": False,
            # MTP speculative decoding: off, auto (on when the file carries an MTP block and it
            # fits the budget), on, or a path to a separate MTP file. Off by default: with the
            # streaming expert budget decode is SSD-bound, and MTP's verify step reads the union of
            # k+1 tokens' experts -- measured a net loss at 1-2 GB caches.
            # It only pays off once ~half the expert table is resident, which the budget forbids.
            "mtp": "off",
            # how many tokens the MTP drafter guesses per round, besides the bonus token the target
            # always accepts -- the verify block is this + 1 (llama.cpp's --spec-draft-n-max counts
            # drafts the same way)
            "mtp_drafts": 2,
            # tokens per prefill chunk, and the checkpoint interval it sets
            "batch_size": 2048,
            # mlx-vlm's KV quantization: 8 bits for K and V; None keeps the cache at f16
            "kv_bits": 8, "kv_group_size": 64, "quantized_kv_start": 0,
            # turn-boundary checkpoints: in-memory entries, the disk tier
            "checkpoints": 5, "checkpoints_disk_gb": 0.0,
            "checkpoints_dir": "~/.flow/checkpoints/",
            # the shared system-prompt checkpoint goes to disk on its own, with the cap off
            "checkpoints_system_prompt": False}


# the knobs both CLIs take: name -> (type, help). A bool is a flag; None is never typed, so a
# setting that stays None means "the model's own answer wins".
KNOBS = {"max_tokens": (int, "tokens to generate"),
         "ctx_size": (int, "context size (kv cache)"),
         "expert_cache_gb": (float, "the resident expert set, in GB"),
         "ngram_cache_gb": (float, "the n-gram table's cache, in GB"),
         "memory_limit_gb": (float, "mlx's memory limit, set before anything allocates"),
         "kv_bits": (int, "KV cache bits: 4, 8 (default), 16"),
         "kv_group_size": (int, "KV quantization group size"),
         "quantized_kv_start": (int, "where the quantized KV starts"),
         "threads": (int, "store read lanes"),
         "coalesce_reads": (bool, "merge contiguous expert misses into one read"),
         "store_nocache": (bool, "bypass the page cache for streamed reads"),
         "mtp": (str, "MTP speculative decoding: auto | on | off | PATH to an MTP file"),
         "mtp_drafts": (int, "MTP drafts per round, besides the bonus token (verify block = n + 1)"),
         "seed": (int, "rng seed"),
         "temperature": (float, "sampling temperature (0 = greedy)"),
         "top_p": (float, "nucleus sampling"),
         "top_k": (int, "top-k sampling"),
         "min_p": (float, "min-p sampling"),
         "enable_thinking": (bool, "ask the template for a thinking block"),
         "thinking_mode": (str, "enabled | disabled | adaptive"),
         "reasoning_effort": (str, "the thinking level to hand the template"),
         "thinking_budget": (int, "thinking tokens before the end marker is forced"),
         "preserve_thinking": (bool, "keep earlier thinking blocks in the history"),
         "batch_size": (int, "tokens per prefill chunk, and between checkpoints"),
         "checkpoints": (int, "in-memory checkpoints, 0 turns them off"),
         "checkpoints_disk_gb": (float, "the disk tier's cap, 0 turns it off"),
         "checkpoints_dir": (str, "where the disk tier lives"),
         "checkpoints_system_prompt": (bool, "keep the shared system-prompt checkpoint on disk, "
                                             "even with the cap off")}


def add_flags(parser, name="--"):
    """Add every knob to a parser, as a flag. A bool knob is spelled after its default: one that
    defaults off is turned on by ``--<name>``, one that defaults on is turned off by ``--no-<name>``
    (so an unset flag leaves the default -- and the config under it -- in charge)."""
    for flag, (kind, help_text) in KNOBS.items():
        dashed = flag.replace("_", "-")
        if kind is bool:
            if DEFAULTS.get(flag) is True:
                parser.add_argument("--no-" + dashed, dest=flag, action="store_const",
                                    const=False, default=None, help="disable: " + help_text)
            else:
                parser.add_argument(name + dashed, action="store_true", default=None,
                                    help=help_text)
        else:
            parser.add_argument(name + dashed, type=kind, default=None, help=help_text)
    # the old spelling of --temperature still works
    parser.add_argument("--temp", dest="temperature", type=float, default=None,
                        help="sampling temperature (0 = greedy)")
    return parser


def typed(args) -> dict:
    """What was typed on the command line -- only what is set, so the config under it still counts."""
    return {knob: getattr(args, knob, None) for knob in KNOBS
            if getattr(args, knob, None) is not None}


def settings(path=None) -> dict:
    """The run settings: this file's top-level keys over the defaults."""
    return {**DEFAULTS, **{k: v for k, v in load(path).items() if not isinstance(v, dict)}}


def load(path=None) -> dict:
    """The config, or ``{}`` when there is no file."""
    p = file_for(path)
    if not p.exists():
        return {}
    with open(p, "rb") as f:
        return tomllib.load(f)


def models(path=None) -> dict:
    """The ``[models]`` table: ``{alias: {model_path: ...}}``. A per-model table overrides the
    top-level settings for that model."""
    return load(path).get("models", {})


def model_settings(name, path=None) -> dict:
    """The settings for one model: the top-level keys, then its own table over them."""
    entry = models(path).get(str(name), {})
    return {**settings(path), **{k: v for k, v in entry.items() if k != "model_path"}}


def resolve(name, path=None) -> Path:
    """A path, or an alias from the config."""
    entry = models(path).get(str(name))
    path = Path(entry["model_path"]).expanduser() if entry else Path(str(name)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist" + (f" (alias {name!r})" if entry else ""))
    return path
