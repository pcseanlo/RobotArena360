#!/usr/bin/env bash
# Run a command inside the Eden Apptainer container with the GPU/Vulkan setup the
# Nyx renderer needs. Used by submit_benchmark.sbatch; also handy interactively:
#
#   bash scripts/slurm/container_env.sh ra360 run --policy gr00t --scenes droid820 --episodes 1
#
# Required environment:
#   EDEN_CONTAINER   path to eden.sif
# Optional:
#   EDEN_ROOT        Eden checkout whose .venv has robotarena360 installed (pip install -e .)
#                    (default: the Eden submodule, <repo>/Eden)
#   ROBOTARENA360_ASSETS   asset release directory (default: <repo>/RobotArena360_assets)
#   EDEN_ASSETS_DIR  where Eden downloads robot/object assets (default: <repo>/.cache/eden_assets;
#                    Eden's own default, ~/.cache/eden/assets, does not persist under --no-home)
#   RA360_ROOT       this repository (default: two levels up from this script)
#   EXTRA_BINDS      additional "-B host:container" arguments
set -euo pipefail

: "${EDEN_CONTAINER:?set EDEN_CONTAINER to the eden.sif path}"
RA360_ROOT=${RA360_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
EDEN_ROOT=${EDEN_ROOT:-$RA360_ROOT/Eden}
[[ -f "$EDEN_ROOT/pyproject.toml" ]] || { echo "Eden not found at $EDEN_ROOT (git submodule update --init, or set EDEN_ROOT)" >&2; exit 2; }
EDEN_ASSETS_DIR=${EDEN_ASSETS_DIR:-$RA360_ROOT/.cache/eden_assets}
ROBOTARENA360_ASSETS=${ROBOTARENA360_ASSETS:-$RA360_ROOT/RobotArena360_assets}
[[ -d "$ROBOTARENA360_ASSETS" ]] || { echo "assets not found at $ROBOTARENA360_ASSETS (run scripts/download_assets.sh or set ROBOTARENA360_ASSETS)" >&2; exit 2; }

mkdir -p "$HOME/.cache/huggingface" "$HOME/.cache/uv" "$HOME/.nv/ComputeCache" "$HOME/.triton" "$EDEN_ASSETS_DIR"
apptainer_tmp=${APPTAINER_TMPDIR:-"/tmp/${USER:-ra360}/apptainer-${SLURM_JOB_ID:-manual}"}
mkdir -p "$apptainer_tmp"

# The command is forwarded through APPTAINERENV_* (plain --env splits on commas).
export APPTAINERENV_RA360_CMD
APPTAINERENV_RA360_CMD=$(printf '%q ' "$@")

# shellcheck disable=SC2086
exec apptainer exec --nv \
  --unsquash \
  --no-home \
  -B "$EDEN_ROOT:/workspace/project" \
  -B "$RA360_ROOT:$RA360_ROOT" \
  -B "$ROBOTARENA360_ASSETS:$ROBOTARENA360_ASSETS" \
  -B "$EDEN_ASSETS_DIR:$EDEN_ASSETS_DIR" \
  -B "$HOME/.cache/huggingface:$HOME/.cache/huggingface" \
  -B "$HOME/.cache/uv:$HOME/.cache/uv" \
  -B "$HOME/.nv/ComputeCache:$HOME/.nv/ComputeCache" \
  -B "$HOME/.triton:$HOME/.triton" \
  -B /tmp:/tmp \
  -B /usr/share/vulkan/icd.d:/host-vulkan-icd:ro \
  ${EXTRA_BINDS:-} \
  --env "HF_HOME=$HOME/.cache/huggingface" \
  --env "UV_CACHE_DIR=$HOME/.cache/uv" \
  --env "ROBOTARENA360_ASSETS=$ROBOTARENA360_ASSETS" \
  --env "EDEN_ASSETS_DIR=$EDEN_ASSETS_DIR" \
  --env "RA360_ROOT=$RA360_ROOT" \
  "$EDEN_CONTAINER" \
  bash -lc '
    set -eo pipefail
    # Point Vulkan at the NVIDIA ICD that Apptainer --nv exposes inside the container.
    nvidia_glx=""
    for candidate in \
      /.singularity.d/libs/libGLX_nvidia.so.0 \
      /usr/local/nvidia/lib64/libGLX_nvidia.so.0 \
      /usr/local/nvidia/lib/libGLX_nvidia.so.0 \
      /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0 \
      /usr/lib64/libGLX_nvidia.so.0 \
      /lib64/libGLX_nvidia.so.0
    do
      if [[ -f "$candidate" ]]; then nvidia_glx="$candidate"; break; fi
    done
    if [[ -n "$nvidia_glx" ]]; then
      printf "%s\n" "{" "  \"file_format_version\": \"1.0.1\"," "  \"ICD\": {" \
        "    \"library_path\": \"$nvidia_glx\"," "    \"api_version\": \"1.4.303\"" "  }" "}" \
        > /tmp/eden_nvidia_icd.json
      export VK_ICD_FILENAMES=/tmp/eden_nvidia_icd.json
    fi
    if [[ -z "${XDG_RUNTIME_DIR:-}" || ! -d "${XDG_RUNTIME_DIR:-}" ]]; then
      export XDG_RUNTIME_DIR="/tmp/runtime-${USER:-$(id -u)}"
      mkdir -p "$XDG_RUNTIME_DIR"; chmod 700 "$XDG_RUNTIME_DIR"
    fi
    source /workspace/project/.venv/bin/activate
    cd "$RA360_ROOT"
    eval "exec $RA360_CMD"
  '
