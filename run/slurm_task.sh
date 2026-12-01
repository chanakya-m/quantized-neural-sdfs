#!/usr/bin/env bash
# One SLURM array task = one job of a config. Submitted by run/common.sh; not run directly.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
CONFIG="$1"; PYTHON="$2"
echo "host $(hostname)  task ${SLURM_ARRAY_TASK_ID}  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
exec "$PYTHON" scripts/sweep.py "$CONFIG" --index "$SLURM_ARRAY_TASK_ID" --device "${DEVICE:-cuda}"
