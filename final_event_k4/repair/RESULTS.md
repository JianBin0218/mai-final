# Can the readout diagnostic predict which side to repair?

The two interventions start from the original frozen K=4 question writer. Three rank-one updates to attention query projections are active only on the writer suffix or only on the native reader. We use identical initial matrices, balanced supervision and optimization schedules within each backbone. Each fitted arm sees 192 training clips twice. Under this design the intervention tests which of these two localized adapters works. Other layers, training losses and adapter sizes remain open.

The joint ESC endpoint requires a positive lower 95% source-group bound on the redirected paired gain and a matched paired lower bound of at least −5 percentage points relative to the original interface. Bootstrap draws keep the three seeds fixed. The prediction specified in advance favored a reader repair for Qwen and a writer repair for MiDashengLM. [Protocol](protocol.txt)

| Domain | Backbone | Original M / R | Writer M / R | Reader M / R |
|---|---|---:|---:|---:|
| ESC | Qwen2-Audio | 85.9 / 3.9 | 73.3 / 7.6 | 84.0 / 4.0 |
| ESC | MiDashengLM | 82.3 / 4.0 | 79.6 / 5.3 | 85.8 / 3.8 |
| DESED | Qwen2-Audio | 53.8 / 8.6 | 47.8 / 8.7 | 51.0 / 9.1 |
| DESED | MiDashengLM | 70.4 / 10.0 | 53.6 / 8.3 | 61.8 / 8.7 |
| Urban 0 dB | Qwen2-Audio | 55.7 / 10.3 | 49.0 / 10.3 | 55.2 / 11.2 |
| Urban 0 dB | MiDashengLM | 41.6 / 10.3 | 36.6 / 8.3 | 40.6 / 8.6 |
| Urban 6 dB | Qwen2-Audio | 54.1 / 8.6 | 50.8 / 9.6 | 54.5 / 8.5 |
| Urban 6 dB | MiDashengLM | 38.1 / 9.3 | 34.5 / 9.0 | 40.7 / 8.4 |
| Dog/engine | Qwen2-Audio | 54.3 / 3.7 | 53.7 / 4.8 | 51.6 / 3.7 |
| Dog/engine | MiDashengLM | 54.8 / 14.3 | 54.9 / 11.2 | 57.0 / 11.8 |

M and R denote complementary-pair both-correct percentages on the original and independent follow-up questions. The urban gain conditions share sources.

| ESC model | Repair side | Matched change (pp) | Redirected change (pp) | Joint endpoint |
|---|---|---:|---:|---|
| Qwen2-Audio | writer | -12.6 [-18.6, -6.8] | +3.6 [+2.1, +5.5] | unmet |
| Qwen2-Audio | reader | -2.0 [-5.1, +1.2] | +0.1 [-0.9, +1.2] | unmet |
| MiDashengLM | writer | -2.7 [-6.6, +0.8] | +1.3 [-0.4, +2.9] | unmet |
| MiDashengLM | reader | +3.5 [+2.0, +5.2] | -0.3 [-1.7, +1.0] | unmet |

The paired Qwen-minus-MiDasheng interaction in redirected accuracy (reader minus writer) was -2.0 [-4.3, +0.4] pp. The respective within-backbone reader-minus-writer differences were -3.5 [-5.5, -1.8] and -1.6 [-2.9, -0.3] pp. A positive interaction alone does not establish the two individual preferences. [Per-seed scores](by_seed.csv) · [All paired intervals](summary.json)

## Prospective follow-ups

New natural recordings use source-video-disjoint development and test partitions. Each backbone and task must pass a full-audio versus text-only development gate before its test split can be used. Identity follow-ups use event stems absent from writer training. Temporal follow-ups reverse the requested order of two annotated, nonoverlapping sounds in the same unmodified clip. The limited number of videos makes the resulting intervals exploratory. [Specification](fresh_protocol.txt)

| Task | Dev / test videos reserved | Model | Full / text paired (%) | Single accuracy gain (pp) | Gate |
|---|---:|---|---:|---:|---|
| time | 7 / 6 | Qwen2-Audio | 0.0 / 7.1 | +0.0 [-10.7, +10.7] | failed |
| time | 7 / 6 | MiDashengLM | 35.7 / 0.0 | +17.9 [+10.7, +25.0] | passed |
| identity | 12 / 24 | Qwen2-Audio | 25.0 / 0.0 | +12.5 [+0.0, +25.0] | failed |
| identity | 12 / 24 | MiDashengLM | 100.0 / 0.0 | +50.0 [+50.0, +50.0] | passed |

| Eligible test | Model | Full follow-up (%) | Original matched / follow-up (%) | Writer matched / follow-up (%) | Reader matched / follow-up (%) |
|---|---|---:|---:|---:|---:|
| identity | MiDashengLM | 100.0 | 97.2 / 47.9 | 95.8 / 52.1 | 97.9 / 50.7 |
| time | MiDashengLM | 66.7 | 80.6 / 51.4 | 63.9 / 50.0 | 69.4 / 48.6 |

Fresh-test columns report single-question accuracy with both layouts equally weighted. Every matched/follow-up read within an arm uses the same memory. Natural order and presence results have different estimands. [Gate, test and per-seed estimates](fresh_summary.json) · [Stimulus manifest](fresh.json)

## Exploratory pooled-audio control

The unchanged native reader receives four or sixteen temporal averages of projected audio. No event classifier or additional training is used. The four-vector setting matches the writer's slot count. These comparisons were specified after seeing the prospective repair scores. [Control specification](pool_protocol.txt)

| Model | Task | Original K=4 | Pooled K=4 | Pooled K=16 | Pooled K=4 minus original (pp) |
|---|---|---:|---:|---:|---:|
| MiDashengLM | identity | 47.9 | 77.1 | 95.8 | +29.2 [+18.1, +41.0] |
| MiDashengLM | time | 51.4 | 58.3 | 62.5 | +6.9 [-2.8, +16.7] |

The recomputed Qwen original reader differed from the preceding experiment on 16 of 16,512 choices across domains and seeds. The previous ESC writer evaluated four stems in a batch including paraphrases. The present evaluation writes two canonical stems together and uses its own recomputed baseline for every contrast. MiDashengLM reproduced all corresponding decisions and hashes.

## Replay

Use the existing pinned Qwen and MiDashengLM environments and restored study waveforms. Point MAI_MODEL_DIR to the pinned local Qwen checkpoint. The preparation script restores fresh clips from the pinned DESED shards and strong-label TSV. The queue runs one GPU program at a time, stopping on a failing command. Each completed arm has a validated checkpoint for a safe restart.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python final_event_k4/repair/prepare_fresh.py
    final_event_k4/repair/run_queue.sh "$GPU_ID"
    OPENBLAS_NUM_THREADS=1 .venv/bin/python final_event_k4/repair/report.py
