# A development-qualified environmental-audio backbone

MiDashengLM-7B-1021 uses a Dasheng spectrogram transformer, five-frame subsampling projector, and a Qwen2.5-Omni-derived text decoder. The authors report general sound classification results on FSD50K and VGGSound. The test varies the acoustic stack and training recipe while retaining a related language-model family. [Model card](https://huggingface.co/mispeech/midashenglm-7b-1021-bf16) · [Technical report, Table 9](https://arxiv.org/html/2508.03983v3)

The [locked protocol](protocol.txt) reserves the original fold-2 pilot for model qualification. Each of 32 disjoint triples supplies four recordings. A pair changes the presence of the queried event by substitution while holding the common event and its temporal position fixed. We score both answer layouts with the original prompt. Text receives the identical question on both sides. Intervals resample 32 whole triples. The no-overlap check concerns recordings used by the project writer.

The held-out test uses four learned query vectors of width 3,584 and the same frozen decoder for writing and reading. The writer receives audio and an event question. Its exact tensor is given to the reader with either the original question or a question about the other independently manipulated event. All three seeds use the same data and schedules as the two earlier models. The rows for the 0 dB and 6 dB urban conditions share sound sources.

## Results

On the 32 development triples, full audio solved 117/128 complementary pairs and text solved 0/128. Individual accuracy was 245/256 versus 128/256. The paired full-minus-text gain was 91.4 percentage points (95% group-bootstrap interval 84.4–96.9), and the individual gain was 45.7 points (42.2–48.4). Full audio had zero tied logits. Four text trials tied and were scored as A. [Development logits](dev_scores.csv) · [Gate decision](dev_result.json)

Each cell gives original-question paired accuracy / redirected paired accuracy / agreement with the original prediction, in percent. The first two require both sides of a truth-changing substitution to be correct. Agreement is measured per reader trial.

| Test condition | Qwen2-Audio | Phi-4-multimodal | MiDashengLM-7B |
|---|---:|---:|---:|
| ESC | 85.8 / 3.5 / 99.0 | 9.4 / 10.3 / 74.2 | 82.3 / 4.0 / 95.4 |
| DESED | 53.9 / 8.6 / 97.5 | 19.3 / 16.3 / 71.3 | 70.4 / 10.0 / 89.4 |
| Urban0 | 55.7 / 10.3 / 97.9 | 15.0 / 13.6 / 71.2 | 41.6 / 10.3 / 92.7 |
| Urban6 | 54.1 / 8.6 / 98.2 | 13.9 / 14.7 / 73.5 | 38.1 / 9.3 / 94.1 |
| DogEngine | 54.3 / 3.7 / 99.7 | 19.6 / 12.6 / 69.8 | 54.8 / 14.3 / 93.3 |

For MiDashengLM on held-out ESC, uncompressed paired accuracy was 85.9%. The four-vector matched-to-redirected loss was 78.3 points (95% interval 71.9–84.5). In trials where the correct answers differ, the old prediction persisted on 94.5%. Agreement was 95.4% after reversing choice order and 55.0% for an independent recording from the same quartet at fixed prompt and layout. Across all five conditions, every source-group interval for the MiDashengLM matched-minus-redirected difference excluded zero.

| MiDashengLM ESC seed | Matched (%) | Redirected (%) | Repeated (%) |
|---|---:|---:|---:|
| 17 | 81.2 | 3.9 | 92.2 |
| 23 | 77.0 | 6.2 | 94.5 |
| 41 | 88.7 | 2.0 | 99.6 |

These results support persistence of an earlier event decision on two acoustic architectures with good original-task discrimination. Phi’s weak discrimination and sensitivity to response layout limit the same inference for Phi. The redirection experiment measures the native reader’s use of a memory. The [single-recording readout experiment](readout/README.md) tests recovery of a second event from the very same tensors. [All models, seeds and controls](comparison.csv) · [Group intervals and paired model differences](results.json)

## Reproduction

Run from the repository root with the [study environment and test recordings](../README.md). The CPU analysis consumes archived predictions. It verifies trial alignment and latent reuse for each new seed, and computes percentile intervals over source groups after averaging the three fixed seeds within each group.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python final_event_k4/third_model/compare.py

For GPU replay use the existing Python 3.10 / PyTorch 2.5.1+cu121 study environment with the auxiliary Pillow and torchvision packages described in the [Phi setup](../cross_model/README.md). Install these additional packages in a separate directory.

    export TMPDIR="$PWD/final_event_k4/tmp" UV_CACHE_DIR="$PWD/final_event_k4/cache/uv" RAYON_NUM_THREADS=1
    mkdir -p "$TMPDIR" "$UV_CACHE_DIR"
    dep="$PWD/final_event_k4/cache/dasheng_deps"
    taskset -c 0-3 uv pip install --target "$dep" --python .venv/bin/python --no-deps transformers==4.55.4
    taskset -c 0-3 uv pip install --target "$dep" --python .venv/bin/python --no-deps --index-url https://download.pytorch.org/whl/cu121 torchaudio==2.5.1+cu121
    .venv/bin/python final_event_k4/third_model/fetch.py
    OPENBLAS_NUM_THREADS=1 .venv/bin/python final_event_k4/third_model/restore_dev.py

With an idle physical GPU index in GPU_ID, the following invocations run sequentially. To use an existing copy of the verified pilot, set PILOT_ROOT to the directory containing final_pair_pilot. A matching writer checkpoint is reused for inference. A clean seed output directory trains the writer from its seed.

    set -e
    runner=final_event_k4/third_model/launch.sh
    "$runner" "$GPU_ID" 17 gate
    for seed in 17 23 41; do "$runner" "$GPU_ID" "$seed" transfer; done
