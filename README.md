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
      config  transformers' builder
    name map  flow's table (320 of 320 names)
   supported  yes
```

`flow run MODEL PROMPT` and `flow serve [MODEL | CONFIG]` are parsed but not built yet;
`tools/flow-poc.py` runs that path today.

## Layout

```txt
flow/cli/          the commands — argparse and printing
flow/inspect.py    the dispatch: path -> ModelSpec, then the mlx-vlm check
flow/load.py       the same dispatch, for a spec that passed it
flow/model.py      ModelSpec — the contract; everything past here is format-agnostic
flow/config.py     ~/.flow/config.toml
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
