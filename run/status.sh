#!/usr/bin/env bash
# Progress of every step: how many jobs are done, trained, partial, waiting or not started.
source "$(dirname "$0")/common.sh"
pick_python
for c in configs/main.yaml configs/ablation.yaml configs/qat.yaml; do
  printf '%-24s ' "$c"; "$PYTHON" scripts/sweep.py "$c" --list | tail -1
done
echo "Details: $PYTHON scripts/sweep.py configs/<step>.yaml --list"
