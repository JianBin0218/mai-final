#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_bin=.venv/bin/python
if [ ! -x "$python_bin" ]; then python_bin=$(command -v python3); fi
case "${1:-}" in
    rank-fit|rank-ask|rank-once) entry=rank_cli ;;
    collect|catalog|query) entry=collection_cli ;;
    *) entry=archive_cli ;;
esac
exec taskset -c 0-3 "$python_bin" final_event_k4/reuse/"$entry".py "$@"
