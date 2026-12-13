#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
card="${1:?preferred physical GPU}"
study=final_event_k4/opus_confirm
cache=final_event_k4/cache/opus_confirm
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$PWD/final_event_k4/tmp" XDG_CACHE_HOME="$PWD/final_event_k4/cache"
mkdir -p "$TMPDIR" "$cache"
exec 8>"$TMPDIR/opus-confirm.lock"
flock 8
cpu=(taskset -c 0-3 .venv/bin/python)
"${cpu[@]}" "$study/prepare_study.py"
streams_changed=false
if [[ ! -s "$study/streams.json" || $(find "$cache/streams" -name '*.ogg' 2>/dev/null | wc -l) -ne 384 ]]; then
    "${cpu[@]}" "$study/encode.py"
    streams_changed=true
fi
if [[ ! -s "$study/voxtral/read.json" || ! -s "$study/dasheng/read.json" || ! -s "$study/qwen/read.json" || $streams_changed == true ]]; then
    taskset -c 0-3 /usr/bin/python3 "$study/record_load.py" "$$" 8>&- >> "$TMPDIR/opus_confirm_load.log" 2>&1 &
fi
for name in qwen dasheng voxtral; do
    rebuild=$streams_changed
    if [[ ! -s "$study/$name/write.json" ]]; then
        bash final_event_k4/repair/launch.sh "$card" "$name" 17 opus_confirm write
        rebuild=true
    fi
    if [[ $rebuild == true || ! -s "$study/$name/pack.json" || $(find "$cache/$name" -name '*.bin' 2>/dev/null | wc -l) -ne 576 ]]; then
        "${cpu[@]}" "$study/experiment.py" "$name" pack
        rebuild=true
    fi
    if [[ $rebuild == true || ! -s "$study/$name/read.json" || ! -s "$study/$name/scores.csv" ]]; then
        bash final_event_k4/repair/launch.sh "$card" "$name" 17 opus_confirm read
    fi
done
"${cpu[@]}" "$study/analyze_results.py"
