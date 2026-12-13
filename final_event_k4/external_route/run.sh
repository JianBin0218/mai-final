#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?idle GPU}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for model in dasheng qwen; do
    folder="final_event_k4/external_route/$model"
    if [[ ! -f "$folder/gate.json" ]]; then
        final_event_k4/repair/launch.sh "$gpu" "$model" 17 ext_route gate
        sleep 3
    fi
    if .venv/bin/python -c 'import json,sys;sys.exit(not any(v["passed"] for v in json.load(open(sys.argv[1])).values()))' "$folder/gate.json"; then
        for seed in 17 23 41; do
            for stage in write read; do
                if [[ ! -f "$folder/$seed/$stage.json" ]]; then
                    final_event_k4/repair/launch.sh "$gpu" "$model" "$seed" ext_route "$stage"
                    sleep 3
                fi
            done
        done
    fi
done
exec taskset -c 0-3 .venv/bin/python final_event_k4/external_route/metrics.py
