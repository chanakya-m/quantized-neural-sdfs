#!/usr/bin/env bash
# Step 5: QAT fine-tuning of trained runs.  configs/qat.yaml   (same usage as step 3)
# Needs step 3 to have finished for those runs; jobs whose run is not trained yet report WAITING.
source "$(dirname "$0")/common.sh"
sweep configs/qat.yaml "${1:-}"
