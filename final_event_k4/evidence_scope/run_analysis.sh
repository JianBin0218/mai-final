#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
t=final_event_k4/tmp
for dependency in evidence-review-test evidence-answer-grade; do
    if [[ ! -s "$t/$dependency.exit" ]]; then tmux wait-for "$dependency-done"; fi
    [[ "$(cat "$t/$dependency.exit")" == 0 ]]
done
for model in qwen dasheng voxtral; do
    taskset -c 0-3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python final_event_k4/evidence_scope/analyze_natural.py "$model"
done
