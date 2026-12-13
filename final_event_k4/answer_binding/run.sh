#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
d=final_event_k4/answer_binding
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/final_event_k4/tmp" PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONOPTIMIZE
stage() {
    taskset -c 0-3 .venv/bin/python -u "$d/$1.py" &
    pid=$!
    rc=0
    echo "$1 pid=$pid" >> "$d/jobs.log"
    wait "$pid" || rc=$?
    echo "$1 pid=$pid exit=$rc" >> "$d/jobs.log"
    if ((rc)); then exit "$rc"; fi
}
stage test_metrics
stage launch
stage analyze
