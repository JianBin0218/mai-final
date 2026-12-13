#!/bin/bash
# Run from any directory. All intermediate files and the job record stay local.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
exec 9>build/.lock
flock -n 9 || { echo 'The focused paper is already building.' >&2; exit 75; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/build" TEXMFVAR="$PWD/build/texmf" TZ=UTC
export SOURCE_DATE_EPOCH=1797033600 FORCE_SOURCE_DATE=1
export TEXINPUTS=".:..:" BIBINPUTS=".:..:" BSTINPUTS=".:..:"
case "$#" in
  0) mode=paper ;;
  1) if [ "$1" = audit ]; then mode=audit; else mode=invalid; fi ;;
  2) if [ "$1" = deep ] && [ -d "$2" ]; then mode=deep; else mode=invalid; fi ;;
  *) mode=invalid ;;
esac
if [ "$mode" = invalid ]; then
  echo 'Usage: bash build.sh [audit | deep /absolute/path/to/query_transfer/single_clip]' >&2
  exit 2
fi
record="$PWD/build/$mode-run.log"
: > "$record"
run_cpu() {
  local stage=$1 status=0 pid
  shift
  taskset -c 0-3 "$@" > "$TMPDIR/$stage.log" 2>&1 &
  pid=$!
  printf '%s pid=%d gpu=none cpus=0-3 ' "$stage" "$pid" >> "$record"
  wait "$pid" || status=$?
  printf 'exit=%d\n' "$status" >> "$record"
  if [ "$status" != 0 ]; then tail -40 "$TMPDIR/$stage.log"; exit "$status"; fi
}
case "$mode" in
  audit|deep)
    root=$(cd ../../.. && pwd)
    here=$PWD
    cd "$root"
    script=final_event_k4/paper/focus
    if [ "$mode" = deep ]; then
      run_cpu link .venv/bin/python "$script/linked.py" --qwen-cache "$2"
      run_cpu audit .venv/bin/python "$script/audit.py" --waves
    else
      run_cpu link .venv/bin/python "$script/linked.py"
      run_cpu audit .venv/bin/python "$script/audit.py"
    fi
    cd "$here"
    run_cpu replay "$root/.venv/bin/python" -I replay.py
    run_cpu tables "$root/.venv/bin/python" -I tables.py
    ;;
  paper) ;;
esac
latex=(pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build memory.tex)
run_cpu pass1 "${latex[@]}"
run_cpu references bibtex build/memory
run_cpu pass2 "${latex[@]}"
run_cpu pass3 "${latex[@]}"
if grep -E 'undefined (references|citations)|Rerun to get|LaTeX Warning:|multiply defined|Overfull|^!' build/memory.log; then exit 1; fi
if grep -E 'Warning--|error message' build/references.log; then exit 1; fi
grep 'Output written' build/memory.log
cp build/memory.pdf build/publish.pdf
mv build/publish.pdf memory.pdf
cp "$record" build/run.log
cat "$record"
