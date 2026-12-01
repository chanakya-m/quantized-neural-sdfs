#!/usr/bin/env bash
# Step 2: prepare every mesh under data/raw/ (normalize, ground truth, point clouds).
# Shapes that are already prepared are skipped, so this is quick if the data came with the code.
source "$(dirname "$0")/common.sh"
pick_python
"$PYTHON" scripts/prepare_data.py --all
