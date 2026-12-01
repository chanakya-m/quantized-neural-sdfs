#!/usr/bin/env bash
# Step 1 (once per machine): make the Python environment (./.venv), then run the smoke test.
#   bash run/1_setup.sh          # on a machine with a GPU, or a laptop
#   bash run/1_setup.sh slurm    # on a cluster login node: smoke test runs as a GPU job
source "$(dirname "$0")/common.sh"

if [ -z "$PYTHON" ] && [ ! -x .venv/bin/python ]; then
  echo "== creating .venv (Python 3.11)"
  if command -v python3.11 >/dev/null; then PY=python3.11
  else
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    uv python install 3.11
    PY="$(uv python find 3.11)"
  fi
  "$PY" -m venv .venv
  .venv/bin/pip install --upgrade pip -q
  .venv/bin/pip install -r requirements.txt -q
fi
pick_python
"$PYTHON" -c "import torch, igl; print('torch', torch.__version__, '| cuda', torch.version.cuda)"

if [ "${1:-}" = "slurm" ]; then
  mkdir -p logs/slurm
  opts=(--job-name=nsdfq-smoke --output=logs/slurm/smoke_%j.out --gres="$SLURM_GRES" --time=01:00:00
        --mem="$SLURM_MEM" --cpus-per-task="$SLURM_CPUS")
  [ -n "$SLURM_ACCOUNT" ] && opts+=(--account="$SLURM_ACCOUNT")
  [ -n "$SLURM_PARTITION" ] && opts+=(--partition="$SLURM_PARTITION")
  [ -n "$SLURM_QOS" ] && opts+=(--qos="$SLURM_QOS")
  sbatch "${opts[@]}" --wrap "$PYTHON scripts/smoke_all.py --device cuda"
  echo "Smoke test submitted. When it finishes, the end of logs/slurm/smoke_<id>.out must say ALL OK."
else
  "$PYTHON" scripts/smoke_all.py --device "$DEVICE"
fi
