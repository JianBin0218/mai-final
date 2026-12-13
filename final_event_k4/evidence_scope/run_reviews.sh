#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
e=final_event_k4/evidence_scope
t=final_event_k4/tmp
if [[ ! -s "$t/evidence-witness-dev.exit" ]]; then tmux wait-for evidence-witness-dev-done; fi
[[ "$(cat "$t/evidence-witness-dev.exit")" == 0 ]]
taskset -c 0-3 .venv/bin/python "$e/agreement.py" dev --rater witness
# Preserve the independent rater's disagreements on test even when calibration agreement is weak.
EVENT_SHARED_MIN_FREE_MIB=34816 bash final_event_k4/repair/launch.sh 5 phi4_text 17 scope_witness test
taskset -c 0-3 .venv/bin/python "$e/agreement.py" test --rater witness
