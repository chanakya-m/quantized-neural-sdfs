#!/usr/bin/env bash
# Every step in one go, for running one share per machine:  PART=2/6 bash run/7_all.sh
# Order: HeatSDF grid control, ablation, main
# benchmark, ShapeNet shapes, QAT, then the extra seeds. With run/plan.json present, each machine runs the jobs the
# plan gives its part (scripts/plan.py); otherwise each config is split evenly.
# QAT jobs whose trained run is not finished yet report WAITING; rerun this later and they start.
# A failed step does not stop the next one.
source "$(dirname "$0")/common.sh"
rc=0
for c in configs/heatsdf_grid.yaml configs/ablation.yaml configs/main.yaml configs/shapenet.yaml configs/qat.yaml configs/seeds.yaml; do
  sweep "$c" || rc=1
done
exit $rc
