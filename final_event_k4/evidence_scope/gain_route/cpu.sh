#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
d=final_event_k4/evidence_scope/gain_route
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>final_event_k4/tmp/evidence-gain-cpu.lock
flock -n 9 || exit 75
for step in "${@:-fit}"; do
  case "$step" in fit|evaluate|check) ;; *) exit 2 ;; esac
  taskset -c 0-3 .venv/bin/python "$d/$step.py" &
  pid=$!
  printf '%s pid=%d gpu=none cpus=0-3\n' "$step" "$pid" > "$d/$step.log"
  status=0
  wait "$pid" || status=$?
  printf 'exit=%d\n' "$status" >> "$d/$step.log"
  if [ "$status" != 0 ]; then exit "$status"; fi
done
