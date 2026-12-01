#!/usr/bin/env bash
# Evaluation-only pass over every finished QAT and control run (added 2026-11-11):
#   scripts/evaluate_extra.py   self-distance, sphere tracing, change from FP32 (own and source model)
#   scripts/evaluate_round3.py  own-surface band, noise control, 512^3 marching cubes
# A QAT model is evaluated at the setting it was fine-tuned for, a control run at the seven baseline
# settings. Rows already written are skipped, so run it again after more QAT runs have finished.
# Split across machines:  PART=2/10 bash run/19_qat_eval.sh   (the int8 engine check is CPU-only; run it on the Mac)
source "$(dirname "$0")/common.sh"
pick_python
part=()
[ -n "${PART:-}" ] && part=(--part "$PART")
status=0
"$PYTHON" scripts/evaluate_extra.py --all runs --qat "${part[@]}" --device "$DEVICE" || status=1
"$PYTHON" scripts/evaluate_round3.py --all runs --qat "${part[@]}" --checks own noise mc512 --device "$DEVICE" || status=1
exit $status
