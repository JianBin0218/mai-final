#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
gpu="${1:?GPU}"
failed=()
for name in salmonn meralion phi qwen dasheng voxtral granite ultravox gemma3n; do
    if [[ -s "final_event_k4/model_panel/$name/literal_test_audit.json" ]]; then continue; fi
    if ! bash final_event_k4/repair/launch.sh "$gpu" "$name" 17 panel literal-test > "final_event_k4/tmp/panel_${name}_literal_test.log" 2>&1; then
        tail -5 "final_event_k4/tmp/panel_${name}_literal_test.log"
        failed+=("$name")
    fi
done
if (( ${#failed[@]} )); then echo "Incomplete: ${failed[*]}"; exit 1; fi
