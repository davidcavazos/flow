# Flow

Streaming AI inference engine for MLX. Simple, minimal, and modular.

Flow loads standard GGUF checkpoints and targets memory-constrained machines running large MoE
models, where only a small fraction of parameters are active per token. Weights for inactive experts
and n-gram embedding tables stream from SSD, with an LRU cache holding the hottest experts in memory.

## Requirements

- Apple Silicon Mac
- Python 3.11+

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Commands

### `flow inspect MODEL_PATH`

What a model is, from its metadata alone: the config, the tokenizer, the tensors and their byte
ranges, the sizes those add up to, and whether the libraries can serve it. Nothing is loaded — a GGUF
is read as a header walk over an mmap, an MLX checkpoint as its `config.json` and safetensors headers.
The tokenizer is built and the model type is resolved through mlx-vlm, so the verdict is the
libraries' own; what they cannot do is reported as a gap, with the file that would close it.

```sh
flow inspect path/to/model.gguf
flow inspect path/to/model-MLX/
flow inspect my-model              # alias from ~/.flow/config.toml
flow inspect my-model --json       # the same thing as data, for tooling
```

The path can be a model alias from the config's `[models]` table; without a config file, paths only.
`inspect` takes no memory limit — it states the numbers (on disk, resident, streamable). `flow run`
and `flow serve` are the ones that compare them against a machine.

```txt
        path  /Users/david/models/Qwen3.5-0.8B-Q4_K_M.gguf
       files  Qwen3.5-0.8B-Q4_K_M.gguf
      format  gguf
architecture  qwen35
     mlx-vlm  mlx_vlm.models.qwen3_5
       model  24 layers, hidden 1024, vocab 248320, 0 experts x 0/token, ctx 262144
   tokenizer  gpt2, vocab 248320, chat template yes
     tensors  320: float32 x133, q4_k x98, q5_k x36, q8_0 x36, q6_k x17
     on disk  521.6 MB -- resident 521.6 MB, streamable 519.6 MB
    kv/token  f32/f32 32.8 KB | f16/f16 16.4 KB | q8/q8 8.70 KB | q8/q4 6.66 KB | q4/q4 4.61 KB -- 8 per-token layers, 2 kv heads x 256
    kv state  26.9 MB f32 -- the hybrid layers, not per token
 kv @ 262144  f32/f32 8.62 GB | f16/f16 4.32 GB | q8/q8 2.31 GB | q8/q4 1.77 GB | q4/q4 1.23 GB
      config  transformers' builder
    name map  flow's table (320 of 320 names)
   supported  yes
```

The `kv` lines are the cache, from the config: what one token costs at each width worth quoting,
what the hybrid layers hold as a constant, and what the model's own context length adds up to. The
cache's own width is the model's compute dtype (f32 for these checkpoints); mlx quantizes at 2, 3,
4, 5, 6 and 8 bits. They are estimates — measured against reality in `.scratch/NOTES.md`.

### `flow run MODEL PROMPT`

One prompt through the whole path: inspect, load if it fits, generate. The answer streams to stdout;
the plan, the memory ledger, the timings and the sha256 go to stderr.

### `flow serve [MODEL | CONFIG]`

An OpenAI-compatible endpoint — `/v1/models` and `/v1/chat/completions`, streaming and tool calls —
over the same inspect, load, generate path as `flow run`. The target is a config file or a model;
with no target it is `~/.flow/config.toml`, and that file must name at least one model. Every flag
beats the config, which beats the defaults. Default port 8000.

Models load on demand, against the memory limit — the hard number for all loaded models together:

- loaded: generate and stream
- not loaded: inspect it — if it cannot fit under the limit, refuse it and move nothing
- fits but no room: evict least-recently-used until it does, then load

What a model costs is weights + arenas + the KV at its context size and cache width, all from the
cache lines above. One generation runs at a time.

```sh
flow serve                                    # ~/.flow/config.toml
flow serve ~/.flow/config.toml --port 8000
flow serve my-model --memory-limit-gb 8
pi -p --no-session --model flow/qwen3.5-0.8b "What is this project about?"
```

## Layout

```txt
flow/cli/          the commands — argparse and printing
flow/inspect.py    the dispatch: path -> ModelSpec, then the mlx-vlm check
flow/load.py       the same dispatch, for a spec that passed it
flow/model.py      ModelSpec — the contract; everything past here is format-agnostic
flow/config.py     ~/.flow/config.toml
flow/serve.py      the server: the OpenAI endpoint, the load-on-demand policy, the ledger
flow/tokenizer.py  format-agnostic tokenizer interface
flow/util.py       bytes, seconds, host memory
flow/formats/      one package per format (gguf/, mlx/)
```

The rule that keeps it small: **everything architecture-specific for a format lives in
`flow/formats/<format>/models/<arch>.py`**, one file each, filling a small protocol (a config builder,
a fix, a name table, ops, a module name). An architecture with no file is the normal case — it runs on
the generic path.

`flow run` and `flow serve` consume the same ModelSpec unchanged: the config, the name map, the byte
ranges, the tokenizer and the size plan are exactly what a loader needs.
