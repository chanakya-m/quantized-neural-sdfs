#!/usr/bin/env bash
# Two more seeds for every method on armadillo, cow, dragon and teapot at 50k (configs/seeds_more.yaml, 48 jobs,
# ~44 GPU h). One share per machine:  PART=2/6 bash run/17_seeds_more.sh
source "$(dirname "$0")/common.sh"
PLAN=""
sweep configs/seeds_more.yaml
