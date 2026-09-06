#!/usr/bin/env bash
# Download the RobotArena360 assets from Hugging Face.
#
#   bash download_assets.sh                     # all 22 scenes + _global  (~4.3 GB)
#   bash download_assets.sh droid820 droid2     # selected scenes + _global
#
# Destination defaults to ./RobotArena360_assets; override with ASSETS_DIR.
# The evaluation launchers read this directory through ROBOTARENA360_ASSETS.
set -euo pipefail

REPO_ID=${REPO_ID:-pcseanlo/RobotArena360_Assets}
ASSETS_DIR=${ASSETS_DIR:-./RobotArena360_assets}
HF_BIN=${HF_BIN:-hf}

if [[ $# -gt 0 ]]; then
  includes=(--include "_global/*" "README.md")
  for s in "$@"; do includes+=("$s/*"); done
  "$HF_BIN" download "$REPO_ID" --repo-type dataset --local-dir "$ASSETS_DIR" "${includes[@]}"
else
  "$HF_BIN" download "$REPO_ID" --repo-type dataset --local-dir "$ASSETS_DIR"
fi

echo "[assets] ready at $(cd "$ASSETS_DIR" && pwd)"
echo "[assets] export ROBOTARENA360_ASSETS=$(cd "$ASSETS_DIR" && pwd)"
