#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
study=final_event_k4/polarity_transfer
exec 8>final_event_k4/tmp/polarity-transfer.lock
flock 8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$PWD/final_event_k4/tmp" XDG_CACHE_HOME="$PWD/final_event_k4/cache"
if [[ ! -s "$study/streams.json" ]]; then
    taskset -c 0-3 .venv/bin/python -u "$study/prepare.py"
fi
for model in voxtral qwen dasheng; do
    if [[ ! -s "$study/$model/audit.json" ]]; then
        bash final_event_k4/repair/launch.sh "${1:-5}" "$model" 17 polarity_transfer
    fi
done
taskset -c 0-3 .venv/bin/python "$study/analyze.py"
taskset -c 0-3 .venv/bin/python "$study/comparison.py"
