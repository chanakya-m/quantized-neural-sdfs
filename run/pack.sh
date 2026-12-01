#!/usr/bin/env bash
# Bundle everything another machine needs into nsdfq_bundle.tgz: code, configs, processed
# data, pinned requirements and upstream repos (for the parity tests). Run from anywhere.
set -euo pipefail
export COPYFILE_DISABLE=1   # no macOS ._ metadata files in the tar
cd "$(dirname "$0")/.."
name=$(basename "$PWD")
cd ..
tar czf "$name/nsdfq_bundle.tgz" \
  --exclude "$name/runs*" --exclude "$name/*.zip" --exclude "$name/data/downloads" --exclude "$name/results" --exclude "$name/logs" \
  --exclude "$name/nsdfq_bundle.tgz" --exclude "*/.git" \
  --exclude "*/__pycache__" --exclude "$name/.venv" --exclude "$name/.pytest_cache" \
  --exclude "$name/repos/Neural-Singular-Hessian/shapespace" --exclude "*.aux" --exclude "*.log" \
  "$name"
ls -lh "$name/nsdfq_bundle.tgz"
