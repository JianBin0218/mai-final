#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
e=final_event_k4/evidence_scope/order_control
if [[ ! -s "$e/language.json" ]]; then tmux wait-for evidence-order-language-done; fi
taskset -c 0-3 .venv/bin/python "$e/language.py" seal
for model in voxtral qwen dasheng; do
    EVENT_SHARED_MIN_FREE_MIB=24576 bash final_event_k4/repair/launch.sh 5 "$model" 17 scope_order_eval reviewed
done
taskset -c 0-3 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python "$e/report.py"
