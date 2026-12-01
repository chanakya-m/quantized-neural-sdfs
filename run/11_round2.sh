#!/usr/bin/env bash
# Round 2 (2026-11-07, after the internal review), one share per machine:  PART=2/6 bash run/11_round2.sh
#   1. configs/qat_control.yaml   full-precision fine-tuning control for QAT (10 short jobs)
#   2. configs/ablation_seeds.yaml  Eikonal-weight ablation: 3 seeds per weight, weights 0.3 and 30 added
#   3. scripts/evaluate_extra.py   second evaluation pass over the 90 main-benchmark runs (layer-wise and
#                                  range variants, FP16/BF16/FP8, self-distance, sphere tracing)
# These jobs are not in the frozen run/plan.json, so each config is split evenly (PLAN is ignored).
# Safe to rerun after a disconnect: finished work is skipped.
source "$(dirname "$0")/common.sh"
PLAN=""
rc=0
sweep configs/qat_control.yaml || rc=1
sweep configs/ablation_seeds.yaml || rc=1
pick_python
part=()
[ -n "${PART:-}" ] && part=(--part "$PART")
"$PYTHON" scripts/evaluate_extra.py --all runs "${part[@]}" --device "$DEVICE" || rc=1
exit $rc
