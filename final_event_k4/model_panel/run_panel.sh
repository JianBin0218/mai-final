#!/usr/bin/env bash
# Resume on an idle GPU after setup.sh and the original study's data restoration.
set -eu
cd "$(dirname "$0")/../.."
gpu="${1:?physical GPU index}"
panel="final_event_k4/model_panel"
failed=()
for model in meralion granite ultravox gemma3n salmonn qwen phi dasheng voxtral; do
    if [[ ! -s "$panel/$model/literal/dev_result.json" ]]; then
        if ! bash final_event_k4/repair/launch.sh "$gpu" "$model" 17 panel > "final_event_k4/tmp/panel_$model.log" 2>&1; then
            failed+=("$model gate")
            continue
        fi
    fi
    case "$model" in qwen|phi|dasheng) continue;; esac
    if .venv/bin/python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["pass"])' "$panel/$model/dev_result.json"; then
        stage=transfer
    else
        stage=explore
    fi
    if ! bash "$panel/followup.sh" "$gpu" "$model" "$stage"; then failed+=("$model $stage"); fi
done
bash "$panel/axis_panel.sh" "$gpu" || failed+=("axis panel")
bash "$panel/literal_test.sh" "$gpu" || failed+=("literal transfer")
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0-3 .venv/bin/python "$panel/median_calibration.py"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0-3 .venv/bin/python "$panel/analyze_panel.py"
if (( ${#failed[@]} )); then echo "Incomplete stages: ${failed[*]}" >&2; exit 1; fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0-3 .venv/bin/python "$panel/verify_complete.py"
