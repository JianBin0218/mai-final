#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=final_event_k4/adaptive_route
exec 8>final_event_k4/tmp/adaptive-route.lock
flock 8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$PWD/final_event_k4/tmp" XDG_CACHE_HOME="$PWD/final_event_k4/cache"
if [[ ! -s "$d/weights.json" ]]; then taskset -c 0-3 .venv/bin/python "$d/fit.py"; fi
if [[ ! -s "$d/streams.json" ]]; then taskset -c 0-3 .venv/bin/python "$d/prepare.py"; fi
for model in voxtral qwen dasheng; do
    if [[ ! -s "$d/$model/audit.json" ]]; then
        bash final_event_k4/repair/launch.sh "${1:-5}" "$model" 17 adaptive_route read
    fi
done
taskset -c 0-3 .venv/bin/python "$d/analyze.py"
