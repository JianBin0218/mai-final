#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec 8>final_event_k4/tmp/resolved-reader.lock
flock 8
for model in voxtral qwen dasheng; do
    bash final_event_k4/repair/launch.sh "${1:-5}" "$model" 17 resolved_reader dialogues
done
taskset -c 0-3 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python final_event_k4/resolved_reader/analyze.py
