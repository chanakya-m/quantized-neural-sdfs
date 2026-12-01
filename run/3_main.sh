#!/usr/bin/env bash
# Step 3: the main benchmark (train all six methods, quantize, evaluate).  configs/main.yaml
#   bash run/3_main.sh          # one job after another on this machine
#   bash run/3_main.sh slurm    # all jobs as a SLURM array
# Rerun the same command after any crash or time-out: finished work is skipped.
source "$(dirname "$0")/common.sh"
sweep configs/main.yaml "${1:-}"
