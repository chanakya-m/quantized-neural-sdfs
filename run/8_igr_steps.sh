#!/usr/bin/env bash
# IGR step-count experiment alone (configs/igr_steps.yaml). DROPPED 2026-10-23 (IGR trains 30k steps); not in 7_all.sh.
source "$(dirname "$0")/common.sh"
sweep configs/igr_steps.yaml "${1:-}"
