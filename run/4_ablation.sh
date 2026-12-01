#!/usr/bin/env bash
# Step 4: HotSpot Eikonal-weight ablation.  configs/ablation.yaml   (same usage as step 3)
source "$(dirname "$0")/common.sh"
sweep configs/ablation.yaml "${1:-}"
