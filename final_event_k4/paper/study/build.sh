#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
exec 9>build/.lock
flock -n 9 || { echo "Another build is running" >&2; exit 75; }
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/build" TEXMFVAR="$PWD/build/texmf" PYTHONDONTWRITEBYTECODE=1 TZ=UTC
export TEXINPUTS=".:..:" BIBINPUTS=".:..:" BSTINPUTS=".:..:"
export SOURCE_DATE_EPOCH=1797033600 FORCE_SOURCE_DATE=1
unset PYTHONPATH PYTHONOPTIMIZE
root=$(cd ../../.. && pwd)
py="$root/.venv/bin/python"
if [ ! -x "$py" ]; then py=$(command -v python3); fi
record="$PWD/build/run.log"
: > "$record"
run_cpu() {
    local label=$1 status=0 pid
    shift
    taskset -c "${STUDY_CORES:-0-3}" "$@" > "$TMPDIR/$label.log" 2>&1 &
    pid=$!
    printf '%s pid=%d gpu=none cores=%s ' "$label" "$pid" "${STUDY_CORES:-0-3}" >> "$record"
    wait "$pid" || status=$?
    printf 'exit=%d\n' "$status" >> "$record"
    if ((status)); then tail -36 "$TMPDIR/$label.log"; exit "$status"; fi
}
mode=${1:-print}
case "$mode" in
    print|tables|replay|source|cpu|paper|poster) ;;
    *) echo "Use print, tables, replay, source, cpu, paper or poster" >&2; exit 2 ;;
esac
if [[ "$mode" = replay || "$mode" = source || "$mode" = cpu ]]; then
    here=$PWD
    cd "$root"
    d=final_event_k4/coupling
    for program in verify_inputs verify_reference test_metrics replay domestic_results recount source_change index_results; do
        run_cpu "$program" "$py" "$d/$program.py"
    done
    if [ "$mode" = source ]; then
        run_cpu audio "$py" "$d/restore.py" --verify
        run_cpu scoring "$py" "$d/test_scoring.py"
        run_cpu states "$py" "$d/verify_states.py"
        run_cpu precision "$py" "$d/precision.py" --from-states
    else
        run_cpu precision "$py" "$d/precision.py"
    fi
    cd "$here"
fi
if [[ "$mode" != print && "$mode" != paper && "$mode" != poster ]]; then
    run_cpu tables "$py" -I make_tables.py
    run_cpu explorer "$py" -I explorer.py
fi
if [ "$mode" = cpu ]; then cat "$record"; exit 0; fi
inspect_log() {
    if grep -E 'undefined (references|citations)|Rerun to get|LaTeX Warning:|multiply defined|Overfull|Missing character:|^!' "build/$1.log"
    then exit 1; fi
    grep 'Output written' "build/$1.log"
}
if [ "$mode" != poster ]; then
    latex=(pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build study.tex)
    run_cpu pass1 "${latex[@]}"
    run_cpu references bibtex build/study
    run_cpu pass2 "${latex[@]}"
    run_cpu pass3 "${latex[@]}"
    inspect_log study
    if grep -E 'Warning--|error message' build/references.log; then exit 1; fi
fi
if [ "$mode" != paper ]; then
    poster=(xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build poster.tex)
    run_cpu board1 "${poster[@]}"
    run_cpu board2 "${poster[@]}"
    inspect_log poster
fi
for name in study poster; do
    if [ "$name" = study ] && [ "$mode" = poster ]; then continue; fi
    if [ "$name" = poster ] && [ "$mode" = paper ]; then continue; fi
    cp "build/$name.pdf" "build/$name.final"
    mv "build/$name.final" "$name.pdf"
done
cat "$record"
