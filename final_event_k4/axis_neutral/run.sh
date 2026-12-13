#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?idle physical GPU}"
for model in dasheng qwen; do
    for seed in 17 23 41; do
        final_event_k4/repair/launch.sh "$gpu" "$model" "$seed" neutral
        sleep 3
    done
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec taskset -c 0-3 .venv/bin/python final_event_k4/axis_neutral/analyze.py
