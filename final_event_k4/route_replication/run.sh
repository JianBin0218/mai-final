#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
study=final_event_k4/route_replication
exec 8>final_event_k4/tmp/route-replication.lock
flock 8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/final_event_k4/cache" TMPDIR="$PWD/final_event_k4/tmp"
if [[ ! -s "$study/streams.json" ]]; then
    taskset -c 0-3 .venv/bin/python -u "$study/prepare.py"
fi
for model in voxtral qwen dasheng; do
    if [[ ! -s "$study/$model/audit.json" ]]; then
        bash final_event_k4/repair/launch.sh "${1:-5}" "$model" 17 route_replication
    fi
done
taskset -c 0-3 .venv/bin/python "$study/analyze.py"
