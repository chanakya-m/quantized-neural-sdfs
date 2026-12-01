#!/usr/bin/env bash
# QAT for StEik, NSH, NeatSDF and HeatSDF (configs/qat_all.yaml, 40 jobs: 20 with the quantizer, 20 controls).
# Needs the trained 50k runs of the five standard shapes in runs/.  Split across machines:  PART=2/3 bash run/16_qat_all.sh
source "$(dirname "$0")/common.sh"
PLAN=""
sweep configs/qat_all.yaml
