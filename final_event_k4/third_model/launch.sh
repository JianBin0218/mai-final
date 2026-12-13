#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?pass a free physical GPU index}"
export EVENT_WRITER_SEED="${2:?pass the training seed}"
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$pids" ]] && ps -o uid= -p "$(paste -sd, <<< "$pids")" | awk -v u="$(id -u)" '$1==u{found=1} END{exit !found}'; then
  echo 'User already has a GPU process.' >&2; exit 1
fi
# Utilization can still describe the just-finished writer after its context is gone.
for attempt in {1..10}; do
  read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  (( mem < 100 )) || { echo "GPU $gpu has an active allocation." >&2; exit 1; }
  if (( util < 5 )); then break; fi
  sleep 1
done
(( util < 5 )) || { echo "GPU $gpu is busy." >&2; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export TMPDIR="$PWD/final_event_k4/tmp" XDG_CACHE_HOME="$PWD/final_event_k4/cache" HF_HOME="$PWD/final_event_k4/cache/hf" HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/final_event_k4/cache/dasheng_deps:$PWD/final_event_k4/cache/phi_deps"
export HF_ENABLE_PARALLEL_LOADING=false CUDA_MODULE_LOADING=LAZY NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export OMP_THREAD_LIMIT=1 NUMBA_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 BLIS_NUM_THREADS=1 ARROW_IO_THREADS=1 GOTO_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ARROW_DEFAULT_MEMORY_POOL=system MALLOC_CONF=background_thread:false NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR" "$HF_HOME"
stage="${3:?pass gate, transfer or readout}"
case "$stage" in
  readout) exec taskset -c 0-3 .venv/bin/python -u final_event_k4/third_model/readout_experiment.py ;;
  gate|transfer) ;;
  *) exit 2 ;;
esac
exec taskset -c 0-3 .venv/bin/python -u final_event_k4/third_model/run_dasheng.py "$stage"
