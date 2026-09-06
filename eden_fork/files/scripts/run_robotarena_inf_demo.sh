#!/usr/bin/env bash
#
# Run one published RobotArena Inf scene with the Open-Pi-Zero policy client.
#
# Prerequisite: start the Open-Pi-Zero Bridge policy server separately.
#
# Usage:
#   bash scripts/run_robotarena_inf_demo.sh
#   SCENE=scene35 bash scripts/run_robotarena_inf_demo.sh --rec --vis
#   HOST=10.0.0.8 PORT=9040 bash scripts/run_robotarena_inf_demo.sh --max-steps 20
#
# Environment:
#   SCENE  RobotArena Inf scene name       [scene14]
#   HOST   Policy server hostname          [127.0.0.1]
#   PORT   Policy server port              [9040]
#
# Any positional arguments are forwarded to inference_policy_client.py.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

SCENE="${SCENE:-scene14}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-9040}"

cd "$PROJECT_DIR"

exec .venv/bin/python \
    examples/projects/manipulation/robotarena_inf/inference_policy_client.py \
    --scene "$SCENE" \
    --host "$HOST" \
    --port "$PORT" \
    "$@"
