#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
e=final_event_k4/evidence_scope
t=final_event_k4/tmp
if [[ ! -s "$t/evidence-structured-dev.exit" ]]; then tmux wait-for evidence-structured-dev-done; fi
[[ "$(cat "$t/evidence-structured-dev.exit")" == 0 ]]
taskset -c 0-3 .venv/bin/python "$e/agreement.py" dev --rater structured
taskset -c 0-3 .venv/bin/python "$e/reliability.py" dev structured
# Preserve independent reviewer disagreement. Numerical comparisons on audited sources remain separate.
EVENT_SHARED_MIN_FREE_MIB=34816 .venv/bin/python "$e/dispatch.py" 5 phi4_text 17 scope_structured test
taskset -c 0-3 .venv/bin/python "$e/agreement.py" test --rater structured
taskset -c 0-3 .venv/bin/python "$e/reliability.py" test structured
taskset -c 0-3 .venv/bin/python "$e/incidence.py" --structured
