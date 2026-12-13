#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?free physical GPU}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for seed in 17 23 41; do for model in dasheng qwen; do
    final_event_k4/repair/launch.sh "$gpu" "$model" "$seed" axis
    sleep 3
done; done
exec taskset -c 0-3 .venv/bin/python final_event_k4/decision_axis/analyze_axis.py
