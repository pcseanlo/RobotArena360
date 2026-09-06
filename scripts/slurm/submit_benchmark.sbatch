#!/usr/bin/env bash
# Submit one benchmark run (one policy) as a Slurm job.
#
#   sbatch scripts/slurm/submit_benchmark.sbatch gr00t [extra ra360 run args...]
#   sbatch --export=ALL,RUN_NAME=pi-kpkd scripts/slurm/submit_benchmark.sbatch pi05 \
#          --set physics.arm_gain_profile=pi-kpkd
#
# The policy server is NOT started here: launch it on a reachable node first
# (docs/POLICY_SERVERS.md) and pass --host/--port, or run it on this node in a
# separate step before invoking ra360 (e.g. from a wrapper that also starts the server).
#
# Environment (export before sbatch, or edit the defaults):
#   EDEN_CONTAINER, EDEN_ROOT, ROBOTARENA360_ASSETS   see container_env.sh
#   RUN_NAME        overrides run.name (default: config value)
#   OUTPUT_ROOT     overrides run.output_root
#
#SBATCH --job-name=ra360
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --constraint=L40S
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --partition=preempt
#SBATCH --output=logs/ra360_%x_%j.out
#SBATCH --error=logs/ra360_%x_%j.err
set -euo pipefail

policy=${1:?usage: submit_benchmark.sbatch POLICY [ra360 run args...]}
shift || true

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
cd "$repo_root"
mkdir -p logs

extra=()
[[ -n "${RUN_NAME:-}" ]] && extra+=(--run-name "$RUN_NAME")
[[ -n "${OUTPUT_ROOT:-}" ]] && extra+=(--output-root "$OUTPUT_ROOT")

echo "[ra360-slurm] job=${SLURM_JOB_ID:-manual} host=$(hostname) policy=$policy args=$*"
exec bash "$script_dir/container_env.sh" ra360 run --policy "$policy" "${extra[@]}" "$@"
