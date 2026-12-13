#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
t=final_event_k4/tmp
for dep in evidence-phi-weights; do
    if [[ ! -s "$t/$dep.exit" ]]; then tmux wait-for "$dep-done"; fi
    [[ "$(cat "$t/$dep.exit")" == 0 ]]
done
grade() {
    EVENT_SHARED_MIN_FREE_MIB=34816 .venv/bin/python final_event_k4/evidence_scope/dispatch.py 5 phi4_text 17 scope_grade "$1"
}
grade dev
if [[ ! -s "$t/evidence-natural-test.exit" ]]; then tmux wait-for evidence-natural-test-done; fi
[[ "$(cat "$t/evidence-natural-test.exit")" == 0 ]]
for model in voxtral qwen dasheng; do grade "$model"; done
