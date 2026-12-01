#!/usr/bin/env bash
# ShapeNet shapes alone (configs/shapenet.yaml). Also part of run/7_all.sh.
source "$(dirname "$0")/common.sh"
sweep configs/shapenet.yaml "${1:-}"
