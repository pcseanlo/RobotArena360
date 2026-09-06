#!/usr/bin/env bash
# Download the RobotArena360 assets from Hugging Face.
#
#   bash download_assets.sh                     # all 22 scenes + _global  (~4.3 GB)
#   bash download_assets.sh droid820 droid2     # selected scenes + _global
#
# Destination defaults to <repo>/RobotArena360_assets, which ra360 finds without any
# configuration. To keep the assets elsewhere, pass ASSETS_DIR and record that path as
# assets.root in configs/local.yaml (or ROBOTARENA360_ASSETS / --assets-root).
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
REPO_ID=${REPO_ID:-pcseanlo/RobotArena360_Assets}
ASSETS_DIR=${ASSETS_DIR:-$repo_root/RobotArena360_assets}
HF_BIN=${HF_BIN:-hf}

if [[ $# -gt 0 ]]; then
  includes=(--include "_global/*" "README.md")
  for s in "$@"; do includes+=("$s/*"); done
  "$HF_BIN" download "$REPO_ID" --repo-type dataset --local-dir "$ASSETS_DIR" "${includes[@]}"
else
  "$HF_BIN" download "$REPO_ID" --repo-type dataset --local-dir "$ASSETS_DIR"
fi

echo "[assets] ready at $(cd "$ASSETS_DIR" && pwd)"
if [[ "$(cd "$ASSETS_DIR" && pwd)" == "$repo_root/RobotArena360_assets" ]]; then
  echo "[assets] ready at the default location; no further configuration needed."
else
  echo "[assets] non-default location: set 'assets: {root: $(cd "$ASSETS_DIR" && pwd)}' in configs/local.yaml"
fi
