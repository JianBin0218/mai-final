#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu="${1:?physical GPU}"
name="${2:?qwen or dasheng}"
export EVENT_WRITER_SEED="${3:?seed}"
entry="${4:-experiment}"
case "$entry" in experiment|relation|pool_control|confirm|axis|neutral|format|length|store|archive|ext_route|wave|rate|voxgate|panel|opus_confirm|opus_dialog|route_replication|polarity_transfer|adaptive_route|adaptive_ask|natural_dialog|referent_route|three_author|three_event|topic_author|topic_tracker|resolved_reader|context_author|context_transfer|scope_judge|scope_reader|scope_policy|scope_rate|scope_native|scope_witness|scope_arm_dev|scope_order_author|scope_grade|scope_order_eval|scope_structured|scope_target_certificate) ;; *) exit 2;; esac
if [[ "$entry" == panel || "$entry" == opus_confirm || "$entry" == opus_dialog || "$entry" == route_replication || "$entry" == polarity_transfer || "$entry" == adaptive_route || "$entry" == adaptive_ask || "$entry" == topic_author || "$entry" == topic_tracker || "$entry" == resolved_reader || "$entry" == context_transfer || "$entry" == context_author || "$entry" == three_author || "$entry" == three_event || "$entry" == referent_route || "$entry" == natural_dialog || -n "${EVENT_SHARED_MIN_FREE_MIB:-}" ]]; then
    exec 9>final_event_k4/tmp/panel-gpu.lock
    flock 9
    if [[ "$entry" == opus_confirm || "$entry" == opus_dialog || "$entry" == route_replication || "$entry" == polarity_transfer || "$entry" == adaptive_route || "$entry" == adaptive_ask || "$entry" == topic_author || "$entry" == topic_tracker || "$entry" == resolved_reader || "$entry" == context_transfer || "$entry" == context_author || "$entry" == three_author || "$entry" == three_event || "$entry" == referent_route || "$entry" == natural_dialog ]]; then
        case "$name" in
            qwen|dasheng) export EVENT_SHARED_MIN_FREE_MIB="${EVENT_SHARED_MIN_FREE_MIB:-20480}" ;;
            voxtral) export EVENT_SHARED_MIN_FREE_MIB="${EVENT_SHARED_MIN_FREE_MIB:-12288}" ;;
        esac
    fi
    gpu=$(taskset -c 0-3 .venv/bin/python final_event_k4/model_panel/idle_gpu.py "$gpu" "$name" "${5:-gate}" "$EVENT_WRITER_SEED")
else
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n "$pids" ]] && ps -o uid= -p "$(paste -sd, <<< "$pids")" | awk -v u="$(id -u)" '$1==u{found=1} END{exit !found}'; then
        echo "User has an active GPU process" >&2; exit 1
    fi
    read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    ((mem < 100 && util < 5)) || { echo "GPU $gpu busy"; exit 1; }
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export TMPDIR="$PWD/final_event_k4/tmp" XDG_CACHE_HOME="$PWD/final_event_k4/cache" HF_HOME="$PWD/final_event_k4/cache/hf" HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_ENABLE_PARALLEL_LOADING=false CUDA_MODULE_LOADING=LAZY NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" ARROW_DEFAULT_MEMORY_POOL=system MALLOC_CONF=background_thread:false
export OMP_THREAD_LIMIT=1 NUMBA_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 BLIS_NUM_THREADS=1 ARROW_IO_THREADS=1 GOTO_NUM_THREADS=1
case "$name" in
llama|phi4_text) unset PYTHONPATH ;;
qwen) export MAI_MODEL_DIR="${MAI_MODEL_DIR:-/tmp2/b12902071/m_final/model}"; unset PYTHONPATH ;;
phi) export PYTHONPATH="$PWD/final_event_k4/cache/phi_deps:$PWD/final_event_k4/cache" ;;
dasheng) export PYTHONPATH="$PWD/final_event_k4/cache/dasheng_deps:$PWD/final_event_k4/cache/phi_deps" ;;
meralion|salmonn|ultravox) export PYTHONPATH="$PWD/final_event_k4/cache/panel_deps:$PWD/final_event_k4/cache/dasheng_deps:$PWD/final_event_k4/cache/phi_deps" ;;
granite|gemma3n) export PYTHONPATH="$PWD/final_event_k4/cache/panel_modern:$PWD/final_event_k4/cache/voxtral_deps:$PWD/final_event_k4/cache/dasheng_deps:$PWD/final_event_k4/cache/phi_deps" ;;
voxtral) export PYTHONPATH="$PWD/final_event_k4/cache/voxtral_deps" ;;
*) exit 2 ;;
esac
script="final_event_k4/repair/$entry.py"
if [[ "$entry" == scope_order_eval ]]; then script=final_event_k4/evidence_scope/order_control/evaluate_order.py; fi
if [[ "$entry" == scope_structured ]]; then script=final_event_k4/evidence_scope/structured_rater.py; fi
if [[ "$entry" == scope_grade ]]; then script=final_event_k4/evidence_scope/grade.py; fi
if [[ "$entry" == scope_order_author ]]; then script=final_event_k4/evidence_scope/order_control/author.py; fi
if [[ "$entry" == scope_rate ]]; then script=final_event_k4/evidence_scope/rate.py; fi
if [[ "$entry" == scope_witness ]]; then script=final_event_k4/evidence_scope/witness.py; fi
if [[ "$entry" == scope_arm_dev ]]; then script=final_event_k4/evidence_scope/pilot_arms.py; fi
if [[ "$entry" == scope_native ]]; then script=final_event_k4/evidence_scope/acoustic.py; fi
if [[ "$entry" == scope_policy ]]; then script=final_event_k4/evidence_scope/policy.py; fi
if [[ "$entry" == scope_judge ]]; then script=final_event_k4/evidence_scope/judge.py; fi
if [[ "$entry" == scope_reader ]]; then script=final_event_k4/evidence_scope/score.py; fi
if [[ "$entry" == confirm ]]; then script=final_event_k4/confirm/score.py; fi
if [[ "$entry" == axis ]]; then script=final_event_k4/decision_axis/experiment_axis.py; fi
if [[ "$entry" == neutral ]]; then script=final_event_k4/axis_neutral/evaluate.py; fi
if [[ "$entry" == format ]]; then script=final_event_k4/answer_format/generate.py; fi
if [[ "$entry" == length ]]; then script=final_event_k4/read_length/evaluate.py; fi
if [[ "$entry" == store ]]; then script=final_event_k4/split_store/experiment_store.py; fi
if [[ "$entry" == archive ]]; then script=final_event_k4/split_store/use_store.py; fi
if [[ "$entry" == ext_route ]]; then script=final_event_k4/external_route/experiment_route.py; fi
if [[ "$entry" == wave ]]; then script=final_event_k4/wave_cache/evaluate_wave.py; fi
if [[ "$entry" == rate ]]; then script=final_event_k4/native_rate/study_rate.py; fi
if [[ "$entry" == voxgate ]]; then script=final_event_k4/voxtral/score_gate.py; fi
if [[ "$entry" == panel ]]; then script=final_event_k4/model_panel/score.py; fi
if [[ "$entry" == opus_confirm ]]; then script=final_event_k4/opus_confirm/experiment.py; fi
if [[ "$entry" == opus_dialog ]]; then script=final_event_k4/opus_dialog/evaluate.py; fi
if [[ "$entry" == route_replication ]]; then script=final_event_k4/route_replication/score.py; fi
if [[ "$entry" == polarity_transfer ]]; then script=final_event_k4/polarity_transfer/score.py; fi
if [[ "$entry" == adaptive_route ]]; then script=final_event_k4/adaptive_route/score.py; fi
if [[ "$entry" == adaptive_ask ]]; then script=final_event_k4/adaptive_route/use_archive.py; fi
if [[ "$entry" == natural_dialog ]]; then script=final_event_k4/natural_dialog/score.py; fi
if [[ "$entry" == referent_route ]]; then script=final_event_k4/referent_route/score.py; fi
if [[ "$entry" == three_author ]]; then script=final_event_k4/three_event/author.py; fi
if [[ "$entry" == three_author && "$name" == gemma3n ]]; then script=final_event_k4/three_event/author_gemma.py; fi
if [[ "$entry" == three_author && "${5:-}" == references ]]; then script=final_event_k4/three_event/author_refs.py; fi
if [[ "$entry" == three_event ]]; then script=final_event_k4/three_event/score.py; fi
if [[ "$entry" == topic_author ]]; then script=final_event_k4/topic_tracker/author.py; fi
if [[ "$entry" == topic_author && "${5:-}" == relative_texts ]]; then script=final_event_k4/topic_tracker/author_alt.py; fi
if [[ "$entry" == topic_tracker ]]; then script=final_event_k4/topic_tracker/score.py; fi
if [[ "$entry" == resolved_reader ]]; then script=final_event_k4/resolved_reader/run_reader.py; fi
if [[ "$entry" == context_author ]]; then script=final_event_k4/context_transfer/author.py; fi
if [[ "$entry" == context_author && "${5:-}" == alternatives ]]; then script=final_event_k4/context_transfer/clarifications.py; fi
if [[ "$entry" == context_transfer ]]; then script=final_event_k4/context_transfer/score_context.py; fi
if [[ "$entry" == scope_target_certificate ]]; then script=final_event_k4/evidence_scope/local_reference/targeted/certificate.py; fi
exec taskset -c 0-3 .venv/bin/python -u "$script" "$name" "${@:5}"
