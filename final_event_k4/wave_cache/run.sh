#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?idle GPU}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for model in dasheng qwen; do
    final_event_k4/repair/launch.sh "$gpu" "$model" 17 wave
    sleep 3
done
exec taskset -c 0-3 .venv/bin/python final_event_k4/wave_cache/analyze_wave.py
