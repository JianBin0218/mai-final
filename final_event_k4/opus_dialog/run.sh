#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
job=final_event_k4/opus_dialog
exec 8>final_event_k4/tmp/opus-dialog.lock
flock 8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$PWD/final_event_k4/tmp" XDG_CACHE_HOME="$PWD/final_event_k4/cache"
cpu=(taskset -c 0-3 .venv/bin/python)
"${cpu[@]}" "$job/third_event.py"
if [[ ! -s "$job/codec.csv" ]]; then "${cpu[@]}" "$job/codec_cost.py"; fi
if [[ ! -s "$job/voxtral/read.json" || ! -s "$job/qwen/read.json" || ! -s "$job/dasheng/read.json" ]]; then
    taskset -c 0-3 /usr/bin/python3 final_event_k4/opus_confirm/record_load.py "$$" "$job/gpu_load.csv" 8>&- >> "$TMPDIR/dialog_load.log" 2>&1 &
fi
for name in qwen dasheng voxtral; do
    for stage in write read; do
        if [[ ! -f "$job/$name/$stage.json" ]]; then
            bash final_event_k4/repair/launch.sh "${1:-5}" "$name" 17 opus_dialog "$stage"
        fi
    done
done
"${cpu[@]}" "$job/analyze.py"
