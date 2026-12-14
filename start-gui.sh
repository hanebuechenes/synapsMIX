#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="/home/cyrano/data/cloud.local.lan/Code/apps/synapsMIX"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR/src"
exec "$REPO_DIR/.venv/bin/python3" "$REPO_DIR/src/gui.py"
