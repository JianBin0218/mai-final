#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=final_event_k4/natural_dialog
exec 8>final_event_k4/tmp/natural-dialog.lock
flock 8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$PWD/final_event_k4/tmp" XDG_CACHE_HOME="$PWD/final_event_k4/cache"
if [[ ! -s "$d/pool.json" ]]; then taskset -c 0-3 .venv/bin/python "$d/select_sources.py"; fi
if [[ ! -s "$d/streams.json" ]]; then taskset -c 0-3 .venv/bin/python "$d/freeze.py"; fi
for model in voxtral qwen dasheng; do
    if [[ ! -s "$d/$model/audit.json" ]]; then
        bash final_event_k4/repair/launch.sh "${1:-5}" "$model" 17 natural_dialog rollouts
    fi
done
taskset -c 0-3 .venv/bin/python "$d/analyze.py"
taskset -c 0-3 .venv/bin/python "$d/figure.py"
