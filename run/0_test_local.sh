#!/usr/bin/env bash
# Rehearse every step at tiny size (minutes, not hours) to catch problems before the real run.
# Uses runs_test/ and results/analysis_test/; never touches the real results.
#   bash run/0_test_local.sh          # continue a previous rehearsal
#   bash run/0_test_local.sh fresh    # start over
source "$(dirname "$0")/common.sh"
pick_python
[ "${1:-}" = "fresh" ] && rm -rf runs_test results/analysis_test
echo "== unit and parity tests";      "$PYTHON" -m pytest -q tests
echo "== data";                       "$PYTHON" scripts/prepare_data.py --all
echo "== step 3 (main), tiny";        "$PYTHON" scripts/sweep.py configs/test/main.yaml --device "$DEVICE"
echo "== step 4 (ablation), tiny";    "$PYTHON" scripts/sweep.py configs/test/ablation.yaml --device "$DEVICE"
echo "== step 5 (QAT), tiny";         "$PYTHON" scripts/sweep.py configs/test/qat.yaml --device "$DEVICE"
echo "== feature grid, tiny";        "$PYTHON" scripts/sweep.py configs/test/fgrid.yaml --device "$DEVICE"
echo "== extra evaluation (grid split), tiny"; "$PYTHON" scripts/evaluate_extra.py runs_test/fgrid/bunny_50000_smoke --only 32:none 4:per_channel 4:per_channel_gridonly 4:per_channel_decoderonly 16:fp16 --mc-res 64 --n-recon 50000 --device "$DEVICE"
echo "== step 6 (analysis)";          "$PYTHON" scripts/analyze.py --runs runs_test --out results/analysis_test
echo "LOCAL TEST OK"
