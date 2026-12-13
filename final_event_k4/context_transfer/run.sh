#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=final_event_k4/context_transfer
exec 8>final_event_k4/tmp/context-transfer.lock
flock 8
export TMPDIR="$PWD/final_event_k4/tmp" XDG_CACHE_HOME="$PWD/final_event_k4/cache" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0-3 .venv/bin/python "$d/freeze.py"
taskset -c 0-3 .venv/bin/python "$d/restore_streams.py"
for model in voxtral qwen dasheng; do
    if [[ ! -f "$d/$model/audit.json" ]]; then
        bash final_event_k4/repair/launch.sh "${1:-5}" "$model" 17 context_transfer factorial
    fi
done
taskset -c 0-3 .venv/bin/python "$d/analyze.py"
taskset -c 0-3 .venv/bin/python "$d/report.py"
