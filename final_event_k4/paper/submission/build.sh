#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p build
exec 9>build/.lock
flock -n 9 || { printf 'Another build is running.\n' >&2; exit 75; }
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD/build" TEXMFVAR="$PWD/build/texmf" TZ=UTC PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1
export TEXINPUTS=".:build:../reuse:..:" BIBINPUTS=".:../reuse:..:" BSTINPUTS=".:..:"
unset PYTHONOPTIMIZE
root=$(cd ../../.. && pwd)
python_bin="$root/.venv/bin/python"
if [ ! -x "$python_bin" ]; then python_bin=$(command -v python3); fi
log="$TMPDIR/run.log"
: >"$log"
run_cpu() {
    local name=$1 result=0 owner
    shift
    taskset -c 0-3 "$@" >"$TMPDIR/$name.log" 2>&1 &
    owner=$!
    printf '%s pid=%d cpu=0-3 gpu=none ' "$name" "$owner" >>"$log"
    wait "$owner" || result=$?
    printf 'exit=%d\n' "$result" >>"$log"
    if ((result)); then tail -28 "$TMPDIR/$name.log" >&2; exit "$result"; fi
}
mode=${1:-paper}
case "$mode" in
    draft|paper|strict) ;;
    *) echo "Use draft, paper or strict." >&2; exit 2 ;;
esac
run_cpu evidence "$python_bin" evidence.py
run_tex() {
    run_cpu "$1" pdflatex -no-shell-escape -recorder -file-line-error -halt-on-error \
        -interaction=nonstopmode -output-directory=build report.tex
}
run_tex pass1
run_cpu bibtex bibtex build/report
run_tex pass2
run_tex pass3
if grep -q 'Rerun to get' build/report.log; then run_tex pass4; fi
if grep -En 'LaTeX Warning:|Package .* Warning:|Overfull|Missing character|undefined|multiply defined|destination with the same identifier' build/report.log; then
    if [[ "$mode" != draft ]]; then echo 'Unresolved typesetting warnings.' >&2; exit 1; fi
fi
grep -E 'Output written' build/report.log
if [[ "$mode" != draft ]]; then
    run_cpu verify "$python_bin" verify.py "--$mode"
    cp build/report.pdf report.pdf.part
    mv report.pdf.part report.pdf
    cat build/verify.log
fi
cat "$log"
