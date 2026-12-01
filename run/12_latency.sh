#!/usr/bin/env bash
# Inference latency (scripts/benchmark_latency.py): full precision vs 8-bit, conversion cost separated
# from arithmetic. One machine is enough (~10 min). Results go to runs/:
#   runs/latency_cuda.json  (GPU: int8 matmul via torch._int_mm / cuBLAS)
#   runs/latency_cpu_x86.json  (an x86 CPU: PyTorch's x86/fbgemm int8 engine)
source "$(dirname "$0")/common.sh"
pick_python
rc=0
if [ "$DEVICE" = "cuda" ]; then
  "$PYTHON" scripts/benchmark_latency.py --runs runs --device cuda --out runs/latency_cuda.json || rc=1
fi
"$PYTHON" scripts/benchmark_latency.py --runs runs --device cpu --reps 10 --out runs/latency_cpu_x86.json || rc=1
exit $rc
