#!/usr/bin/env bash
# Review follow-up of 2026-11-10, one share per machine:  PART=2/6 bash run/15_round3.sh
#   1. scripts/evaluate_round3.py  own-surface band, Gaussian-noise control and 512^3 meshing for the 90
#      main-benchmark models (GPU). The int8-engine check is CPU-only and runs on the Mac (run/0_test_local.sh
#      shows the call); it is not part of this step.
#   2. configs/igr_100k.yaml  IGR at 100k steps on armadillo, cow and the sofa (3 jobs, ~6-7 h each).
source "$(dirname "$0")/common.sh"
PLAN=""
rc=0
pick_python
part=()
[ -n "${PART:-}" ] && part=(--part "$PART")
"$PYTHON" scripts/evaluate_round3.py --all runs "${part[@]}" --device "$DEVICE" || rc=1
sweep configs/igr_100k.yaml || rc=1
exit $rc
