#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?idle physical GPU}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
run_stage() {
    local model="$1" seed="$2" stage="$3" key="$2"
    if [[ "$stage" == dev ]]; then key=dev; fi
    if [[ -s "final_event_k4/answer_format/$model/$key.audit.json" ]]; then
        taskset -c 0-3 .venv/bin/python final_event_k4/answer_format/measure.py "$model" "$stage" "$seed"
    else
        final_event_k4/repair/launch.sh "$gpu" "$model" "$seed" format "$stage"
        sleep 3
    fi
}
for model in dasheng qwen; do
    run_stage "$model" 17 dev
    if .venv/bin/python -c 'import json,sys; sys.exit(not any(v["passed"] for v in json.load(open(sys.argv[1])).values()))' "final_event_k4/answer_format/$model/gate.json"; then
        for seed in 17 23 41; do
            run_stage "$model" "$seed" test
        done
    fi
done
exec taskset -c 0-3 .venv/bin/python final_event_k4/answer_format/measure.py
