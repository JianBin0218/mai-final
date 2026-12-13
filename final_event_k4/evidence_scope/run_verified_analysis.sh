#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
for dependency in evidence-structured-test evidence-answer-grade; do
    taskset -c 0 .venv/bin/python final_event_k4/evidence_scope/after_job.py "$dependency"
done
for model in qwen dasheng voxtral; do
    taskset -c 0-3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python final_event_k4/evidence_scope/analyze_natural.py "$model"
done
