#!/usr/bin/env bash
# Feature-grid SDF (seventh model), one share per machine:  PART=2/6 bash run/13_fgrid.sh
#   1. configs/fgrid.yaml          train the 15 models and run the standard evaluation (joint quantization)
#   2. scripts/evaluate_extra.py   variants, grid-only / decoder-only quantization, self-distance, sphere tracing
# Safe to rerun after a disconnect: finished work is skipped.
source "$(dirname "$0")/common.sh"
PLAN=""
rc=0
sweep configs/fgrid.yaml || rc=1
pick_python
part=()
[ -n "${PART:-}" ] && part=(--part "$PART")
"$PYTHON" scripts/evaluate_extra.py --all runs --methods fgrid "${part[@]}" --device "$DEVICE" || rc=1
exit $rc
