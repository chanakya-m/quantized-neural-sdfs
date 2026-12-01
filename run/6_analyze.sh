#!/usr/bin/env bash
# Step 6: tables and figures from every result so far -> results/analysis/. Safe to run any time.
source "$(dirname "$0")/common.sh"
pick_python
"$PYTHON" scripts/analyze.py --runs runs --out results/analysis
