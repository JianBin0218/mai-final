#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?idle physical GPU}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export EVENT_STORE_COHORT="${2:-fresh}"
case "$EVENT_STORE_COHORT" in
    fresh) output=final_event_k4/split_store ;;
    broad) output=final_event_k4/split_store/broad ;;
    *) exit 2 ;;
esac
for model in dasheng qwen; do
    folder="$output/$model"
    if [[ ! -f "$folder/gate.json" ]]; then
        final_event_k4/repair/launch.sh "$gpu" "$model" 17 store gate
        sleep 3
    fi
    if .venv/bin/python -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$folder/gate.json"; then
        for seed in 17 23 41; do
            for stage in write read; do
                if [[ ! -f "$folder/$seed/$stage.json" ]]; then
                    final_event_k4/repair/launch.sh "$gpu" "$model" "$seed" store "$stage"
                    sleep 3
                fi
            done
        done
    fi
done
exec taskset -c 0-3 .venv/bin/python final_event_k4/split_store/report_store.py
