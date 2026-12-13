#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
gpu="${1:?GPU}"
fail=()
for name in salmonn voxtral phi granite ultravox gemma3n; do
    if [[ -s final_event_k4/model_panel/axis/$name/41/audit.json && -s final_event_k4/model_panel/axis/$name/23/audit.json && -s final_event_k4/model_panel/axis/$name/17/audit.json ]]; then continue; fi
    if ! bash final_event_k4/repair/launch.sh "$gpu" "$name" 17 panel axis-sweep > "final_event_k4/tmp/panel_${name}_axis_sweep.log" 2>&1; then
        tail -7 "final_event_k4/tmp/panel_${name}_axis_sweep.log"
        fail+=("$name")
    fi
done
if (( ${#fail[@]} )); then echo "Incomplete axes: ${fail[*]}"; exit 1; fi
