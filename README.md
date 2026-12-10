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
        path  path/to/my-model.gguf
       files  my-model.gguf
      format  gguf
architecture  qwen35moe
     mlx-vlm  mlx_vlm.models.qwen3_5_moe
       model  40 layers, hidden 2048, vocab 248320, 256 experts x 8/token, ctx 262144
   tokenizer  gpt2, vocab 248320, chat template yes
     tensors  753: float32 x368, q6_k x252, iq2_s x78, iq3_s x39, q8_0 x8, iq4_xs x3, bfloat16 x2, q2_k x2, q3_k x1
     on disk  14.1 GB -- resident 2.13 GB, streamable 11.9 GB
    kv/token  f32/f32 41.0 KB | f16/f16 20.5 KB | q8/q8 10.9 KB | q8/q4 8.32 KB | q4/q4 5.76 KB -- 10 per-token layers, 2 kv heads x 256
    kv state  65.9 MB f32 -- the hybrid layers, not per token
 kv @ 262144  f32/f32 10.8 GB | f16/f16 5.43 GB | q8/q8 2.92 GB | q8/q4 2.25 GB | q4/q4 1.58 GB
      caches  expert 745.3 MB floor to 11.9 GB
  min memory  2.88 GB -- resident 2.13 GB + the floors
      config  transformers' builder
    name map  flow's table (753 of 753 names)
   supported  yes
```

`caches` is what the streaming budgets can cost, per kind: the floor a budget is clamped up to — the
least a run can ask for and still route a call — and the size of the streamable set, which is what a
budget that covers it costs. A model with no experts and no n-gram table has nothing here.

The `kv` lines are the cache, from the config: what one token costs at each width worth quoting,
what the hybrid layers hold as a constant, and what the model's own context length adds up to. The
cache's own width is the model's compute dtype (f32 for these checkpoints); mlx quantizes at 2, 3,
4, 5, 6 and 8 bits. They are estimates, not measurements.

### `flow run MODEL PROMPT`

One prompt through the whole path: inspect, load if it fits, generate. The answer streams to stdout;
the plan, the memory ledger, the timings and the sha256 go to stderr.

Two budgets say what may live on SSD, in GB because that is how a box is quoted:

- `--expert-cache-gb` — the resident expert set (default 1)
- `--ngram-cache-gb` — the n-gram table's cache (default 0)

Each is clamped at both ends: up to the floor (a call routes `top_k` experts, so it needs slots to
land them in), and down to the size of the set — a budget that covers the set is full residency, and
allocates nothing it will not use. A negative budget asks for full residency outright. The store
reads the tensors that stream straight off the file, so nothing is repacked: a GGUF's tensor table and
a checkpoint's safetensors headers both give byte ranges, and the model runs from where it lives.

```sh
flow run my-model "Tell me a short story" --expert-cache-gb 2
flow run my-moe-model "..." --expert-cache-gb 1 --ngram-cache-gb 1
```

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
curl http://127.0.0.1:8000/v1/chat/completions -d '{"model": "my-model",
  "messages": [{"role": "user", "content": "What is this project about?"}]}'
```

### Logging

The engine reports through one mechanism, gated by a level: `none`, `error`, `warning`, `info`
(default), `debug`. Printing never affects what a run computes. Set it in `~/.flow/config.toml`
(`logging_level = "debug"`) or per call (`--logging-level debug`); the command line beats the config.

- `info` — what is happening: loads, requests, the decode count, the prefill bar
- `debug` — the detail: prefix-cache hits, checkpoint writes, the raw messages and answers

## Tests

The default run is the fast unit tests — no downloads, no model loading:

```sh
pytest                # the fast suite (the default)
pytest -m all         # everything, slow suites included
```

The slow suites are marked and kept out of the default run:

```sh
pytest -m models      # tiny-random supported-model tests: download, convert to GGUF, load
pytest -m imports     # the import-order matrix, a subprocess per case
```

The model tests cache their checkpoints and conversions under `tests/models/`, and they hold many
open files — runs are parallel by default (`-n auto`; each worker is its own process, so the
open-file budget is per worker; see `tests/conftest.py`). The GGUF conversion downloads the llama.cpp
converter into `tests/models/` on first use and needs torch; without torch those tests skip.

Each model test checks its entry in `flow/supported_models.json` (HF `model_type` → capabilities:
`mlx`, `gguf`, `mlx.mtp`, `gguf.mtp`, `mlx.vision`, `gguf.vision`, or the `no-mtp` / `no-vision`
entry when the model itself lacks that block — no entry at all means flow does not support it).

### One model at a time

The supported-model tests are parametrized by model type — `qwen3.5`, `qwen3.5-moe`, `qwen4-moe`
(the `tiny-random/` org prefix is added at download) — so `-k` picks them out:

```sh
pytest -m models -k "qwen4-moe"                    # one model
pytest -m models -k "qwen3.5"                      # qwen3.5 + qwen3.5-moe
pytest "tests/test_supported_models.py::test_mlx_mtp[qwen4-moe]" -m models # one test, one model
```

`-k` is a substring match, so `qwen3.5` catches `qwen3.5-moe` too; `-k "qwen3.5 and not moe"` is
the dense model alone. The per-model tests are `test_mlx`, `test_gguf`, `test_mlx_mtp` and
`test_gguf_mtp` — each loads its model once, checks logits against a pure mlx-vlm baseline and the
streaming plan, and (for the MTP pair) that the drafter's on/off output matches.

## Layout

The pipeline is five plain functions, and the tree follows it:

```txt
flow/__init__.py   the public API: install, inspect, Settings, ModelSpec, ModelPlan, Model, Metrics
flow/spec.py       ModelSpec — the format-agnostic IR; pure queries, JSON, the human report
flow/plan.py       ModelPlan — the budget clamps, the ledger, fits, the pre-made args
flow/engine.py     Model.load / generate / chat, Metrics — the sanctioned side effects
flow/settings.py   Settings, the resolution chain, the config file, the CLI flag table
flow/inspect.py    the dispatch: path -> ModelSpec, then the mlx-vlm check
flow/formats/      one package per format (gguf/, mlx/): fills a ModelSpec, nothing else
flow/runtime/      private to the load path: store, experts, leaves, mtp, checkpoints, ops, tree
flow/server/       the OpenAI endpoint — app.py (the App and its routes, the side effects) over
                   chat/parse/tools/thinking/wire (pure transformations) + manager (load, evict)
                   + mlx.py (the one place mlx-vlm's server surface is touched)
flow/cli/          the commands — argparse, the progress bar, the log level
flow/log.py        the engine's one side effect: level-gated reporting (none/error/warning/info/debug)
flow/tokenizer.py  format-agnostic tokenizer interface
flow/util.py       bytes, seconds, host memory, the log line's formatting helpers
```

The layering rules: formats never load; `spec`/`plan`/`engine` never import a format; `runtime/` is
private to the load path; `cli/` and `server/` are the only layers that print or serve, and both
consume `Model` and `Metrics` and nothing below. In `server/`, `app.py` holds the side effects and
the routes; the logic is the pure modules it calls, each doing one focused job.

Reporting is one mechanism: `flow/log.py`. The engine, the runtime and the server report through
its four level functions; how much is shown is `logging_level` (`~/.flow/config.toml` or
`--logging-level`), default `info`. Printing never affects what a run computes.

The rule that keeps it small: **everything architecture-specific for a format lives in
`flow/formats/<format>/models/<arch>.py`**, one file each, filling a small protocol (a config builder,
a fix, a name table, ops, a module name). An architecture with no file is the normal case — it runs on
the generic path.

`flow run` and `flow serve` are the same pipeline: inspect, plan, load, generate. The server adds
the OpenAI wire, the load-on-demand policy and the LRU ledger; the CLI adds the rendering.

## The public API

```python
import flow

spec = flow.inspect(model_path)          # what the model is, from its file alone
plan = spec.plan(settings)               # what it would cost, whether it fits, the args
model = plan.load()                      # raises PlanError when it does not fit
answer, metrics = model.generate(prompt, on_token=lambda t, last: print(t, end=""))
reply, metrics = model.chat(messages)    # template render + generate
```

`Settings` resolves request > `[models.NAME]` > `[flow]` top-level > model metadata > flow defaults.
`ModelSpec`, `ModelPlan`, `Settings` and `Metrics` are dataclasses with `to_dict`/`from_dict` (JSON)
and `__str__` (the human report the CLI prints). `flow.install()` runs on import — idempotent and
order-independent; `FLOW_NO_INSTALL=1` opts out.
