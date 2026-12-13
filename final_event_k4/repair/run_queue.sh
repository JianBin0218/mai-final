#!/usr/bin/env bash
# Synchronous commands hand off via process exit; no periodic status checks.
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU_ID="${1:?physical GPU}"
stage="${2:-all}"
D=final_event_k4/repair
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1
job() {
  local model="$1" seed="$2" entry="$3" phase="${4:-}" log
  log="final_event_k4/tmp/repair-${model}-${seed}-${entry}-${phase}.log"
  if ! "$D/launch.sh" "$GPU_ID" "$model" "$seed" "$entry" "$phase" > "$log" 2>&1; then
    tail -40 "$log" >&2
    exit 1
  fi
  # Allow the driver's utilization sample for the exiting context to expire.
  sleep 3
}
if [[ "$stage" == all ]]; then
  for seed in 17 23 41; do for model in qwen dasheng; do job "$model" "$seed" experiment; done; done
elif [[ "$stage" != after_repair ]]; then
  exit 2
fi
taskset -c 0-3 .venv/bin/python "$D/analyze_repair.py"
for model in qwen dasheng; do
  job "$model" 17 relation gate
  if .venv/bin/python -c 'import json,sys; sys.exit(0 if any(t["passed"] for t in json.load(open(sys.argv[1])).values()) else 1)' "$D/$model/gate.json"; then
    for seed in 17 23 41; do job "$model" "$seed" relation test; done
    job "$model" 17 pool_control
  fi
done
taskset -c 0-3 .venv/bin/python "$D/fresh_stats.py"
