#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?pass a free physical GPU index}"
export EVENT_WRITER_SEED="${2:?pass the training seed}"
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$pids" ]] && ps -o uid= -p "$(paste -sd, <<< "$pids")" | awk -v u="$(id -u)" '$1==u{found=1} END{exit !found}'; then
  echo 'User already has a GPU process.' >&2; exit 1
fi
read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
(( mem < 100 && util < 5 ))
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export TMPDIR="$PWD/final_event_k4/tmp" XDG_CACHE_HOME="$PWD/final_event_k4/cache" HF_HOME="$PWD/final_event_k4/cache/hf" HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/final_event_k4/cache/phi_deps:$PWD/final_event_k4/cache"
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ARROW_DEFAULT_MEMORY_POOL=system MALLOC_CONF=background_thread:false NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR" "$HF_HOME"
entry="${3:-run_phi}"
case "$entry" in run_phi|format_control) ;; *) exit 2 ;; esac
exec taskset -c 0-3 .venv/bin/python -u "final_event_k4/cross_model/$entry.py"
