#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?GPU}"
model="${2:?model}"
stage="${3:-transfer}"
for seed in 17 23 41; do
    dir="final_event_k4/model_panel/$model/$seed"
    if [[ ! -s "$dir/writer.csv" || ( "$seed" = 17 && ! -s "$dir/full.csv" ) ]]; then
        bash final_event_k4/repair/launch.sh "$gpu" "$model" "$seed" panel "$stage" > "final_event_k4/tmp/panel_${model}_transfer$seed.log" 2>&1
    fi
    if [[ "$stage" == transfer && ! -s "final_event_k4/model_panel/axis/$model/$seed/audit.json" ]]; then
        bash final_event_k4/repair/launch.sh "$gpu" "$model" "$seed" panel axis > "final_event_k4/tmp/panel_${model}_axis$seed.log" 2>&1
    fi
done
