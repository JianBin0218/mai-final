#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
exec 9>build/.lock
flock -n 9 || exit 75
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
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
    local cmd=$1 rc=0 pid
    shift
    taskset -c 0-3 "$@" > "$TMPDIR/$cmd.log" 2>&1 &
    pid=$!
    printf '%s pid=%d gpu=none cores=0-3 ' "$cmd" "$pid" >> "$record"
    wait "$pid" || rc=$?
    printf 'exit=%d\n' "$rc" >> "$record"
    if ((rc)); then tail -35 "$TMPDIR/$cmd.log"; exit "$rc"; fi
}
case "$#" in
  0) ;;
  1)
    here=$PWD
    cd "$root"
    d=final_event_k4/answer_binding
    case "$1" in
      replay|sources) ;;
      *) exit 2 ;;
    esac
    run_cpu tests "$py" "$d/test_metrics.py"
    run_cpu analyze "$py" "$d/analyze.py"
    run_cpu count "$py" "$d/audit.py"
    run_cpu margins "$py" "$d/margins.py"
    if [ "$1" = sources ]; then
        run_cpu sources "$py" "$d/audit.py" --sources
    fi
    cd "$here"
    run_cpu tables "$py" -I make_tables.py
    ;;
  *) exit 2 ;;
esac
latex=(pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build binding.tex)
run_cpu pass1 "${latex[@]}"
run_cpu references bibtex build/binding
run_cpu pass2 "${latex[@]}"
run_cpu pass3 "${latex[@]}"
if grep -E 'undefined (references|citations)|Rerun to get|LaTeX Warning:|multiply defined|Overfull|^!' build/binding.log; then exit 1; fi
if grep -E 'Warning--|error message' build/references.log; then exit 1; fi
grep 'Output written' build/binding.log
cp build/binding.pdf build/final.pdf
mv build/final.pdf binding.pdf
cat "$record"
