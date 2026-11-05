# Flow

Streaming AI inference engine for MLX.

Simple, minimal, and modular.

Flow loads standard GGUF checkpoints and targets memory-constrained machines running large MoE models, where only a small fraction of parameters are active per token. Weights for inactive experts and n-gram embedding tables stream from SSD, with an LRU cache holding the hottest experts in memory.

## Requirements

- Apple Silicon Mac
- Python 3.10+

## Setup

Create a virtual environment and install the package with its dependencies. Test extras are optional.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```
