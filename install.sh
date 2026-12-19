#!/usr/bin/env bash
# Install flow into a venv (default: .venv next to this script).
#
# Two steps, because mlx-kquant pins mlx==0.32.3 while mlx-vlm wants a newer
# mlx: the resolver downgrades mlx-vlm, so it is force-upgraded afterwards
# with --no-deps (httpx comes with it, since --no-deps skips dependencies).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${1:-$SCRIPT_DIR/.venv}"

[ -d "$VENV_DIR" ] || python3 -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

PIP="uv pip"
command -v uv &>/dev/null || PIP="pip"

cd "$SCRIPT_DIR"
$PIP install -U -e ".[dev]"
$PIP install -U mlx-vlm httpx --no-deps

$PIP show mlx-kquant mlx-vlm 2>/dev/null | grep -E "^(Name|Version)"