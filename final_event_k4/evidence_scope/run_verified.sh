#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
artifact=final_event_k4/evidence_scope
logdir=final_event_k4/tmp
# The producing jobs atomically finish before signalling their named tmux events.
for dependency in 'evidence-arm-dev evidence-arm-dev-done' 'evidence-media evidence-media-v1-done'; do
    read -r name event <<< "$dependency"
    if [[ ! -s "$logdir/$name.exit" ]]; then
        tmux wait-for "$event"
    fi
    [[ "$(cat "$logdir/$name.exit")" == 0 ]]
done
taskset -c 0-3 .venv/bin/python "$artifact/seal.py"
for model in voxtral qwen dasheng; do
    EVENT_SHARED_MIN_FREE_MIB=24576 .venv/bin/python final_event_k4/evidence_scope/dispatch.py 5 "$model" 17 scope_reader human
done
