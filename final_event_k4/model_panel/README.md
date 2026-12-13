# Environmental sound identity across audio-language models

Each development model sees the same 32 ESC-50 source groups, 128 distinct waveforms, and 128 complementary question pairs with counterbalanced Yes/No option order. Both waveforms in a pair receive the identical question and options. Pure text therefore scores 50% on individual decisions and 0% on both-correct pairs. The 95% intervals resample source groups. The literal Yes/No diagnostic retains the same groups, with duplicate option layouts contributing no extra independent evidence.

The canonical development gate and fixed writer experiment are in [protocol.txt](protocol.txt). The gate-negative writer supplement was specified after an initial MERaLiON result and is exploratory. [Exploratory protocol](exploratory_protocol.txt). The waveform ranking and text subtraction diagnostics are documented separately. [Readout diagnostics](diagnostics.txt).

| Output | Interpretation |
|---|---|
| [scorecard.csv](scorecard.csv) | One row per checkpoint with the common ESC results. |
| [gates.csv](gates.csv) | Native A/B and literal Yes/No, including paired accuracy, single accuracy and within-pair waveform ranking. Interval columns bound the full-minus-text gain. |
| [calibration.csv](calibration.csv) | Paired change from subtracting the same question's text-only answer margin. |
| [median_calibration.csv](median_calibration.csv) | Leave-one-group-out development correction and transfer of frozen development thresholds to independent recordings. The literal test uses ESC and DESED. |
| [comparison.csv](comparison.csv) | Three writer seeds and full audio on ESC, DESED, UrbanSound8K at two mixing levels, and the DogEngine replication. Both-correct rates require discrimination of complementary audio. |
| [paired_contrasts.csv](paired_contrasts.csv) | Source-matched differences from each checkpoint's full reader and the original Qwen2-Audio writer. |
| [axis_comparison.csv](axis_comparison.csv) | All nine checkpoints on ESC and DESED with source-group intervals for the donor-coordinate transplant and equal-norm sham. The post-hoc six-checkpoint sweep is identified explicitly. [Extension estimates](axis/summary.json) and [original Qwen and MiDasheng results](../decision_axis/summary.json). |

The writer sees a single event question without options, appends four learned vectors, and saves four hidden states. The paired reader receives that same stored tensor for the original or the alternate question. The learner has 192 training recordings and three matched 384-update schedules. The frozen full-audio reader uses the same native prompt and answer labels. Each new writer must match its checkpoint's native full-audio A/B logits on an original training clip before fitting. The ESC and DESED axis evaluations reserve completely separate source groups from direction fitting.

The conflict repeat metric measures agreement with the writer's original prediction on recordings for which the two correct answers differ. The independent-recording comparison preserves the prompt, layout and source group, thus measuring agreement expected from each model's marginal answer preferences. The three-seed average is formed within source group before uncertainty estimation.

## Three-seed K=4 results

The held-out ESC condition contains 128 waveforms from 32 source groups. Matched and redirected columns require both complementary waveforms to be answered correctly. Excess repeat is the percentage-point difference between repeating the old prediction on the same recording and the expected repeat from independently sampled recordings within the same source group, target and answer layout.

| Checkpoint | Full-audio paired (%) | Matched paired (%) | Redirected paired (%) | Excess repeat (pp) |
|---|---:|---:|---:|---:|
| Qwen2-Audio | 56.2 | 85.8 | 3.5 | 43.5 |
| MiDashengLM-7B | 85.9 | 82.3 | 4.0 | 40.5 |
| Phi-4-multimodal | 3.5 | 9.4 | 10.3 | 5.1 |
| Voxtral-Mini-3B-2507 | 24.6 | 24.6 | 12.5 | 11.8 |
| MERaLiON-2-3B | 18.8 | 30.9 | 11.6 | 0.5 |
| SALMONN-7B | 0.0 | 21.1 | 18.5 | 20.2 |
| Granite-Speech-3.3-2B | 0.0 | 1.7 | 2.2 | 1.2 |
| Ultravox-v0.5-1B | 0.0 | 6.6 | 6.0 | 3.0 |
| Gemma-3n-E4B-it | 0.0 | 8.5 | 8.3 | 1.1 |

The signed effect of transferring the old-answer coordinate, relative to its equal-norm orthogonal control, was 84.6 pp in Qwen2-Audio, 81.3 pp in MiDashengLM and 1.2 pp in MERaLiON on ESC. MERaLiON met the prespecified endpoint on both ESC and DESED. Its ESC sham contrast was positive in seeds 17 and 23 and negative in seed 41. The behavior and intervention measurements answer different questions and are retained separately in the source-group tables.

SALMONN’s uncalibrated literal predictions reached 50% on both independent quartet tests. A single Yes-minus-No margin threshold of 4.625, fixed using the balanced development recordings, gave 75.0% on ESC and 76.2% on DESED. Both-correct paired accuracy reached 53.9% on each. This supplementary calibration uses full audio. The K=4 transfer measurements above retain their original reader.

## Reproduction

Use the original study's restored audio, virtual environment, model snapshots and dependency overlays. Fetch additional pinned model files with `bash final_event_k4/model_panel/setup.sh`. Access to Google Gemma 3n and Meta Llama follows their upstream checkpoint permissions. SALMONN uses the original adapter and source code with separately verified Vicuna and Whisper weights. [Upstream fingerprint comparison](salmonn_components/upstream_comparison.json).

Run `bash final_event_k4/model_panel/run_panel.sh 5` from the project checkout. Each model waits for the single project GPU lock. The launcher checks current usage before allocating an idle card. Persistent per-seed checkpoints, raw scores, original and alternate question identifiers, waveform manifests and tensor hashes support resumption and reanalysis. Recompute the tables on CPU with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0-3 .venv/bin/python final_event_k4/model_panel/analyze_panel.py`.
