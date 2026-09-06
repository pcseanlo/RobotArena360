#!/usr/bin/env bash
# Upload the staged RobotArena360 assets to the Hugging Face dataset repo.
#
#   bash upload_assets_to_hf.sh            # upload everything
#   bash upload_assets_to_hf.sh droid820   # upload one scene folder only
#   DRY_RUN=1 bash upload_assets_to_hf.sh  # list what would be sent
#
# Requires `hf` (huggingface_hub >= 1.0) and a login with write access:
#   hf auth login
set -euo pipefail

REPO_ID=${REPO_ID:-pcseanlo/RobotArena360_Assets}
ASSETS_DIR=${ASSETS_DIR:-/home/pangchil/group_data/RobotArena360_assets}
HF_BIN=${HF_BIN:-hf}
DRY_RUN=${DRY_RUN:-0}
subset=${1:-}

# Local bookkeeping files that must not be published.
EXCLUDES=(--exclude "PRUNE_LOG.txt" --exclude "MANIFEST.md" --exclude "**/__pycache__/**" --exclude "**/.DS_Store")

if [[ -n "$subset" ]]; then
  src="$ASSETS_DIR/$subset"
  [[ -d "$src" ]] || { echo "No such scene folder: $src" >&2; exit 2; }
  dest="$subset"
else
  src="$ASSETS_DIR"
  dest="."
fi

echo "[hf-upload] repo=$REPO_ID  src=$src  dest=$dest"
echo "[hf-upload] files=$(find "$src" -type f ! -name PRUNE_LOG.txt ! -name MANIFEST.md | wc -l)  size=$(du -sh --apparent-size "$src" | cut -f1)"

if [[ "$DRY_RUN" == "1" ]]; then
  find "$src" -type f ! -name PRUNE_LOG.txt ! -name MANIFEST.md | sed "s|$ASSETS_DIR/||" | sort
  exit 0
fi

if [[ -n "$subset" ]]; then
  # Single scene: plain upload keeps the folder name in the repo.
  "$HF_BIN" upload "$REPO_ID" "$src" "$dest" \
    --repo-type dataset \
    "${EXCLUDES[@]}" \
    --commit-message "Add $subset"
else
  # upload-large-folder resumes across interruptions and parallelises the
  # ~200 MB .ply files; it is the recommended path for multi-GB dataset pushes.
  "$HF_BIN" upload-large-folder "$REPO_ID" "$src" \
    --repo-type dataset \
    "${EXCLUDES[@]}" \
    --num-workers "${HF_WORKERS:-8}"
fi

echo "[hf-upload] done: https://huggingface.co/datasets/$REPO_ID"
