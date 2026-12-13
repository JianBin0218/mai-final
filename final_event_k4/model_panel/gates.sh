#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
gpu="${1:?GPU}"
shift
failed=()
for model in "$@"; do
    if [[ -f final_event_k4/model_panel/$model/literal/dev_result.json ]]; then continue; fi
    snapshots=("$model")
    case "$model" in
        ultravox) snapshots+=(llama);;
        salmonn) snapshots+=(salmonn_components);;
    esac
    .venv/bin/python final_event_k4/model_panel/wait_snapshot.py "${snapshots[@]}"
    if ! bash final_event_k4/repair/launch.sh "$gpu" "$model" 17 panel > "final_event_k4/tmp/panel_$model.log" 2>&1; then
        tail -8 "final_event_k4/tmp/panel_$model.log"
        failed+=("$model")
    fi
done
if (( ${#failed[@]} )); then echo "Need attention: ${failed[*]}"; exit 1; fi
