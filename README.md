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

### Dynamic context/expert pool

The expert cache and the KV cache share one **pool**: what the memory limit leaves after the resident
set, the hybrid layers' constant state and the n-gram cache. The expert cache takes whatever the
context has not used yet, so it starts as large as it can and shrinks as the conversation grows --
the two always stay inside the pool. Two budgets shape it, in GB because that is how a box is quoted:

- `--max-expert-cache-gb` — the most the expert cache may grow to (default None = as much as the
  budget allows). Set it and the cache respects it, capped at the budget; unset and it derives the
  largest that fits.
- `--ngram-cache-gb` — the n-gram table's cache (default 0). Fixed, not part of the pool.

The pool shrinks in blocks of `--pool-block-size-mb` (default 256): each time the context outgrows
the room the cache leaves, the cache drops a block -- freed, then allocated fresh and empty, warming
as it runs. Either budget is clamped at both ends: up to the floor (a call routes `top_k` experts, so
it needs slots to land them in), and down to the size of the set — a budget that covers the set is
full residency, and allocates nothing it will not use. The store reads the tensors that stream straight
off the file, so nothing is repacked: a GGUF's tensor table and a checkpoint's safetensors headers both
give byte ranges, and the model runs from where it lives.

```sh
flow run my-moe-model "..." --max-expert-cache-gb 4 --ngram-cache-gb 1
```

### Per-turn prefill planning

The prefill chunk is sized per turn, against the prompt's token count. A wide chunk is fast, and its
activations come out of the same pool the expert cache lives in -- so a long prompt resizes the cache
down for the duration of the prefill and rebuilds it after. The cache is a decode lever, not a
prefill one (routing is near-uniform, so its size barely moves the prefill hit rate); what it holds
is memory. `--cache-for-prefill auto` (default) drops it only when the wider chunk pays for the
rebuild, `keep` never does, `drop` always does. `--expert-cache-cycles` (default 1) is how many token
cycles of experts the rebuild holds; below one cycle the cache evicts what it is about to read. The
batch a turn ran is on its own prefill line, and a drop, rebuild or resize is logged at warning.

The wide prefill path copies a resident expert out of the arena instead of re-reading it from SSD,
so the cache serves prefill too.

`--expert-cache-share` (default 0.4) is the cache's share of the pool's room; the prefill chunk takes
the rest. Measured over an 8x cache range, decode moves +13-25% and prefill -45 to -70%, so prefill
is the more sensitive side and the balanced default sits below half: lower favours prefill, higher
favours decode. The cache's floor is hard -- a call routes `top_k` experts, so it needs slots at any
share.

A long prompt resizes the cache away for the duration of the prefill and rebuilds it after, because
the resize empties it and the prefill starts cold either way -- what it buys is the wider chunk.
`auto` prices that per turn against the prompt's token count; `keep` and `drop` force it. It only
fires when the cache is large enough that resizing it away actually buys width.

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
flow/__init__.py   the public API: inspect, Settings, ModelSpec, ModelPlan, Model, Metrics
flow/spec.py       ModelSpec — the format-agnostic IR; pure queries, JSON, the human report
flow/plan.py       ModelPlan — the budget clamps, the ledger, fits, the pre-made args
flow/engine.py     Model.load / generate / chat, Metrics — the sanctioned side effects
flow/settings.py   Settings, the resolution chain, the config file, the CLI flag table
flow/inspect.py    the dispatch: path -> ModelSpec, then the mlx-vlm check
flow/formats/      one package per format (gguf/, mlx/): fills a ModelSpec, nothing else
flow/runtime/      private to the load path: stream (the budgets), store, experts, leaves, mtp,
                   checkpoints, session, ops, tree, partition, dtypes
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
and `__str__` (the human report the CLI prints). Importing flow loads nothing but the libraries;
`flow.install()` puts the patches mlx-vlm needs on at the first `plan.load()`.
