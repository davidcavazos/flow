# Flow

Streaming AI inference engine for MLX. Simple, minimal, and modular.

Flow loads standard GGUF checkpoints and targets memory-constrained machines running large MoE
models, where only a small fraction of parameters are active per token. Weights for inactive experts
and n-gram embedding tables stream from SSD, with an LRU cache holding the hottest experts in memory.

## Requirements

- Apple Silicon Mac
- Python 3.11+

Supported model types are the keys of `flow/supported_models.json`. Anything else still loads, with
a note that it is untested -- unless the libraries cannot build it at all, which `flow inspect`
reports as a gap.

## Setup

```sh
./install.sh            # creates .venv, installs, then force-upgrades mlx-vlm
source .venv/bin/activate
```

`install.sh` is the two-step install the pinned dependency conflict needs: mlx-kquant pins
`mlx==0.32.3` and mlx-vlm asks for a newer one, so the resolver downgrades mlx-vlm and the script
upgrades it again with `--no-deps`.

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

`caches` is, per kind, the floor a budget is clamped up to and the size of the streamable set.
The `kv` lines are estimates from the config: what one token costs at each width, what the hybrid
layers hold as a constant, and what the model's context length adds up to.

### `flow run MODEL PROMPT`

One prompt through the whole path: inspect, load if it fits, generate. The answer streams to stdout;
the plan, the memory ledger, the timings and the sha256 go to stderr.

```sh
flow run my-model "Tell me a short story"
```

### `flow serve [MODEL | CONFIG]`

An OpenAI-compatible endpoint — `/v1/models` and `/v1/chat/completions`, streaming and tool calls —
over the same inspect, load, generate path as `flow run`. The target is a config file or a model;
with no target it is `~/.flow/config.toml`, and that file must name at least one model. Every flag
beats the config, which beats the defaults. Default port 8042.

Models load on demand, against the memory limit — the hard number for all loaded models together:

- loaded: generate and stream
- not loaded: inspect it — if it cannot fit under the limit, refuse it and move nothing
- fits but no room: evict least-recently-used until it does, then load

`memory_limit_gb` is that server-wide number. `memory_budget_gb` is one model's own room, capped at
the limit; set it to keep a model inside a smaller share of the server.

What a model costs is weights + arenas + the KV at its context size and cache width, all from the
cache lines above. One generation runs at a time.

```sh
flow serve                                    # ~/.flow/config.toml
flow serve ~/.flow/config.toml --port 8042
flow serve my-model --memory-limit-gb 8
curl http://127.0.0.1:8042/v1/chat/completions -d '{"model": "my-model",
  "messages": [{"role": "user", "content": "What is this project about?"}]}'
```

`tools/pi-run.py MODEL "prompt"` starts the server on port 8001, sends the prompts through the pi
agent, and stops the server — an end-to-end check of the whole path.

A tool call the parser cannot read is saved to `~/.flow/errors/tool_calls/<sha256>.log`: the model,
the knobs, and the model's whole text. The text is what the parser reads, so the file parses again
on its own — a shape that fails is one to add, and the directory is the list of them.

### Memory: the expert/context pool

The expert cache and the KV cache share one pool: what the memory limit leaves after the resident
set, the hybrid layers' state, the n-gram cache and the prefill chunk's activations. The expert cache
takes what the context has not used, and shrinks by `--pool-block-size-mb` (default 256) blocks as
the conversation grows -- freed, then allocated fresh and empty, warming as it runs.

- `--max-expert-cache-gb` (default: as much as the pool allows) — the cache's ceiling.
- `--ngram-cache-gb` (default 0) — the n-gram table's cache. Fixed, outside the pool.
- `--expert-cache-share` (default 0.4) — the cache's share of the pool; the prefill chunk takes the
  rest. Prefill is the more sensitive side, so the default sits below half.
- `--cache-for-prefill auto|keep|drop` (default auto) — drop the cache for a long prompt only when
  the wider chunk pays for the rebuild; `--expert-cache-cycles` (default 1) sizes the rebuild.

Every budget is clamped at both ends: up to the floor (a call routes `top_k` experts and needs slots
to land them in), down to the size of the set (a budget that covers it is full residency).

```sh
flow run my-moe-model "..." --max-expert-cache-gb 4 --ngram-cache-gb 1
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
pytest -m imports     # the patch-order cases, a subprocess per case
```

The model tests cache their checkpoints and conversions under `tests/models/`, and they hold many
open files — runs are parallel by default (`-n auto`; each worker is its own process, so the
open-file budget is per worker; see `tests/conftest.py`). The GGUF conversion downloads the llama.cpp
converter into `tests/models/` on first use and needs torch; without torch those tests skip.

Each model test checks its entry in `flow/supported_models.json` (HF `model_type` → the formats and
features tested for it: `gguf`, `mlx`, and the `.mtp` / `.vision` / `.checkpoints` suffixes).
`flow inspect` uses it only to mark an untested combination — a model with no entry still loads,
with a note saying it is untested.

### One model at a time

The tests are parametrized by the keys of `flow/supported_models.json` (the `tiny-random/` org
prefix is added at download), so `-k` picks one out:

```sh
pytest -m models -k "qwen4-moe"                    # one model type
pytest -m models -k "qwen3.5"                      # every key containing it
pytest "tests/test_supported_models.py::test_mlx_mtp[qwen4-moe]" -m models
```

Each model is tested per format (`test_mlx`, `test_gguf`) and per feature (`.mtp`, `.vision`,
`.checkpoints`): one load, then logits against a pure mlx-vlm baseline, the streaming plan, the
drafter's on/off output, and a conversation resumed from a checkpoint written by another process.

## Layout

The pipeline is five plain functions, and the tree follows it: inspect, plan, load, generate.
`flow run` and `flow serve` are that same pipeline; the server adds the OpenAI wire, the
load-on-demand policy and the LRU ledger, the CLI adds the rendering.

Two rules keep it small. **Everything architecture-specific for a format lives in
`flow/formats/<format>/models/<arch>.py`** -- one file each, all of it optional; an architecture with
no file is the normal case and runs on the generic path. And **`flow/log.py` is the only place that
prints**, so nothing a run reports can change what it computes.

Every module's docstring says what it holds; `flow/runtime/` is private to the load path.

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
and `__str__` (the human report the CLI prints). Importing flow loads nothing but the libraries;
`flow.install()` puts the patches mlx-vlm needs on at the first `plan.load()`.
