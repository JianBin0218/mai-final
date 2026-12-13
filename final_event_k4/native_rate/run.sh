#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?idle GPU}"
for model in dasheng qwen; do
    for stage in write read; do
        if [[ -f "final_event_k4/native_rate/held/$model/$stage.json" && -f "final_event_k4/native_rate/broad/$model/$stage.json" ]]; then
            continue
        fi
        final_event_k4/repair/launch.sh "$gpu" "$model" 17 rate "$stage"
        sleep 3
    done
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec taskset -c 0-3 .venv/bin/python final_event_k4/native_rate/analyze_rate.py
