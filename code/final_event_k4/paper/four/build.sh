#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD/build" TEXMFVAR="$PWD/build/texmf" TZ=UTC PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1797379200 FORCE_SOURCE_DATE=1
export TEXINPUTS=".:build:../submission:../reuse:..:" BIBINPUTS=".:../reuse:..:" BSTINPUTS=".:..:"
unset PYTHONOPTIMIZE
python_bin=../../../.venv/bin/python
if [ ! -x "$python_bin" ]; then python_bin=$(command -v python3); fi
run_cpu() {
    local log=$1
    shift
    taskset -c 0-3 "$@" >"build/$log.log" 2>&1 || { tail -28 "build/$log.log"; exit 1; }
}
run_tex() {
    run_cpu "$1" pdflatex -no-shell-escape -recorder -file-line-error -halt-on-error \
        -interaction=nonstopmode -output-directory=build "$2.tex"
}
run_cpu session "$python_bin" session.py --speaker
if [ "${1:-strict}" != session ]; then
    run_cpu data "$python_bin" tables.py
    run_tex pass1 report
    run_cpu bib bibtex build/report
    run_tex pass2 report
    run_tex pass3 report
    if grep -q 'Rerun to get' build/report.log; then run_tex pass4 report; fi
    grep -E 'Output written' build/report.log
fi
# Match the standalone poster's output basename, which affects the PDF ID.
for step in board1 board2; do
    run_cpu "$step" env -C build TEXINPUTS=".:../../reuse:" xelatex -no-shell-escape -recorder \
        -file-line-error -halt-on-error -interaction=nonstopmode ../poster.tex
done
if [ "${1:-strict}" = draft ]; then exit 0; fi
if [ "${1:-strict}" = session ]; then
    run_cpu session-check "$python_bin" check.py --session
    cat build/session-check.log
    cp build/poster.pdf .
    exit 0
fi
run_cpu verify "$python_bin" check.py --strict
cat build/verify.log
cp build/report.pdf build/poster.pdf .
