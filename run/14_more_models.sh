#!/usr/bin/env bash
# Remaining planned models (2026-11-09), one share per machine:  PART=2/6 bash run/14_more_models.sh
#   1. configs/ablation_igr.yaml  IGR Eikonal weights 0.03 / 0.3 / 1 on the five standard shapes (15 jobs)
#   2. configs/igr_normals.yaml   IGR with normals on the 15 shape-density pairs (15 jobs)
source "$(dirname "$0")/common.sh"
PLAN=""
rc=0
sweep configs/ablation_igr.yaml || rc=1
sweep configs/igr_normals.yaml || rc=1
exit $rc
