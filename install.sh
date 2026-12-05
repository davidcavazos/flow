#!/usr/bin/env bash
set -euo pipefail

# install.sh — Install flow dependencies, then upgrade mlx-vlm to the latest
# compatible version. mlx-kquant pins mlx==0.32.3, which conflicts with
# mlx-vlm>=0.8.4's requirement of mlx>=0.32.4. We work around this by doing a
# two-step install: normal deps first, then force-upgrade mlx-vlm.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${1:-$SCRIPT_DIR/.venv}"

echo "Usage: $0 [venv_dir]"
echo "  venv_dir  Path to virtual environment (default: $SCRIPT_DIR/.venv)"
echo ""


# ── Create venv if needed ─────────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment at $VENV_DIR …"
    python3 -m venv "$VENV_DIR"
fi

# Activate the venv
echo "Activating $VENV_DIR …"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# ── Choose uv or pip ──────────────────────────────────────────────────────
if command -v uv &>/dev/null; then
    PIP="uv pip"
    echo "Using uv for package installation"
else
    PIP="pip"
    echo "Using pip for package installation"
fi

# ── Step 1: normal install (mlx-vlm gets downgraded by resolver) ─────────
echo ""
echo "Step 1: Installing dependencies (this will pull an older mlx-vlm …)"
cd "$SCRIPT_DIR"
$PIP install -U -e ".[dev]"
echo ""

# ── Step 2: force-upgrade mlx-vlm to the latest (no-deps skips the conflict)
# mlx-vlm 0.8.3+ needs httpx but --no-deps won't pull it
$PIP install -U mlx-vlm --no-deps
$PIP install httpx
echo ""

# ── Summary ───────────────────────────────────────────────────────────────
echo "Done! Installed versions:"
$PIP show mlx-kquant mlx-vlm 2>/dev/null | grep -E "^(Name|Version)"
echo ""
echo "Test: python -c \"from mlx_vlm.utils import get_model_and_args; m,t = get_model_and_args({'model_type':'qwen4_exp'}); print('qwen4_exp →', t)\""
