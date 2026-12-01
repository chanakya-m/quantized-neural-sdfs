# Shared helpers for the run/ scripts. Not run directly.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source run/settings.sh

pick_python() {
  if [ -n "$PYTHON" ]; then :;
  elif [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python;
  else echo "No Python environment: run  bash run/1_setup.sh  first." >&2; exit 1; fi
}

# sweep CONFIG [slurm]: run every job of a config here, or submit them as a SLURM job array.
sweep() {
  local config="$1" mode="${2:-}"
  pick_python
  if [ -z "${RUNS_MIGRATED:-}" ]; then   # once per script: update run folders made under older settings (nothing deleted)
    "$PYTHON" scripts/migrate_runs.py --runs runs
    RUNS_MIGRATED=1
  fi
  if [ "$mode" = "slurm" ]; then
    local n; n=$("$PYTHON" scripts/sweep.py "$config" --count)
    mkdir -p logs/slurm
    local opts=(--array="0-$((n - 1))%${SLURM_MAX_PARALLEL}" --job-name="nsdfq-$(basename "$config" .yaml)"
                --output="logs/slurm/%x_%A_%a.out" --gres="$SLURM_GRES" --time="$SLURM_TIME"
                --mem="$SLURM_MEM" --cpus-per-task="$SLURM_CPUS")
    [ -n "$SLURM_ACCOUNT" ] && opts+=(--account="$SLURM_ACCOUNT")
    [ -n "$SLURM_PARTITION" ] && opts+=(--partition="$SLURM_PARTITION")
    [ -n "$SLURM_QOS" ] && opts+=(--qos="$SLURM_QOS")
    sbatch "${opts[@]}" run/slurm_task.sh "$config" "$PYTHON"
    echo "Submitted $n jobs. Check progress with:  bash run/status.sh"
  else
    local part=()
    [ -n "${PART:-}" ] && part=(--part "$PART")   # e.g. PART=2/6: this machine's share of the jobs
    [ -n "${HELPER:-}" ] && part=(--helper "$HELPER" --parts "${HELP_PARTS:-3}")   # extra machine, see sweep.py --helper
    [ -n "${PART:-}" ] && [ -z "${HELPER:-}" ] && [ -n "${PLAN:-}" ] && [ -f "$PLAN" ] && part+=(--plan "$PLAN")
    [ -n "${POOL:-}" ] && part+=(--pool "$POOL")   # e.g. POOL=1-9/15: only these shares, then PART splits them
    "$PYTHON" scripts/sweep.py "$config" --device "$DEVICE" "${part[@]}"
  fi
}
