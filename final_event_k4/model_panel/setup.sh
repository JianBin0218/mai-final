#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
base="$PWD/final_event_k4"
mkdir -p "$base/tmp" "$base/cache/uv"
export TMPDIR="$base/tmp" UV_CACHE_DIR="$base/cache/uv" UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=2 RAYON_NUM_THREADS=2
taskset -c 0-3 uv pip install --python .venv/bin/python --target "$base/cache/panel_deps" --no-deps sentencepiece==0.2.0 einops==0.8.1 transformers==4.50.1 tokenizers==0.21.4 protobuf==5.29.3
taskset -c 0-3 uv pip install --python .venv/bin/python --target "$base/cache/panel_modern" --no-deps peft==0.17.1 timm==1.0.22
taskset -c 0-3 .venv/bin/python "$base/model_panel/fetch.py" meralion granite llama whisper_turbo_processor ultravox gemma3n salmonn salmonn_components
