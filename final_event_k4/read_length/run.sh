#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?idle physical GPU}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for model in dasheng qwen; do
    final_event_k4/repair/launch.sh "$gpu" "$model" 17 length dev
    sleep 3
    if .venv/bin/python -c 'import sys,json;sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' "final_event_k4/read_length/$model/gate.json"; then
        for seed in 17 23 41; do
            final_event_k4/repair/launch.sh "$gpu" "$model" "$seed" length test
            sleep 3
        done
    fi
done
exec taskset -c 0-3 .venv/bin/python final_event_k4/read_length/report_length.py
