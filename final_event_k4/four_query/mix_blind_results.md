# Does the writing question help the same language-model writer?

The [secondary plan](mix_blind.md) was set after the development sweep, before evaluating the new quartets. All three language-model conditions read four consecutive acoustic vectors. Omit removes the question at ingestion using the same Matched+ weights. Blind+ removes the question in training as well, matching the original 10,752 labels, initialization and order. Both write only once. Neither can have a gap between original and follow-up performance, since the question never enters the writer at inference. Fixed also writes once but has a different architecture and reader positions.

This check reuses the 48 controlled quartets and fits 23, 41, 53, 67 and 79, with no model selection. Rates are percentages. Contrasts give percentage points and pointwise 95% intervals from 20,000 draws. Resample quartets and fits, pairing the latter only within the language-model writer family. All decision rules also require the corresponding quartet-only intervals.

| Reader | System | M | P | Single | P per fit |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | Matched+ | 73.85 | 6.74 | 50.07 | 6.12, 6.45, 6.84, 6.18, 8.14 |
| Qwen2-Audio | Selected 25% | 66.43 | 8.96 | 51.26 | 8.33, 7.68, 8.59, 12.83, 7.36 |
| Qwen2-Audio | Omit | 4.32 | 4.32 | 50.30 | 5.99, 3.52, 0.52, 0.13, 11.46 |
| Qwen2-Audio | Blind+ | 63.31 | 63.31 | 80.83 | 55.47, 64.71, 62.11, 67.19, 67.06 |
| Qwen2-Audio | Fixed | 72.24 | 72.24 | 85.77 | 73.44, 73.05, 71.88, 72.40, 70.44 |
| MiDashengLM | Matched+ | 67.73 | 6.58 | 50.10 | 6.58, 6.18, 7.55, 5.73, 6.84 |
| MiDashengLM | Selected 0% | 67.73 | 6.58 | 50.10 | 6.58, 6.18, 7.55, 5.73, 6.84 |
| MiDashengLM | Omit | 8.15 | 8.15 | 50.64 | 5.60, 5.86, 4.17, 11.07, 14.06 |
| MiDashengLM | Blind+ | 20.36 | 20.36 | 57.86 | 14.84, 13.15, 7.81, 25.78, 40.23 |
| MiDashengLM | Fixed | 72.86 | 72.86 | 86.02 | 72.66, 72.66, 72.14, 74.22, 72.66 |

| Reader | Contrast | ΔM | ΔP | Repair vs Matched+ |
|---|---:|---:|---:|---:|
| Qwen2-Audio | Omit − Matched+ | −69.53 [−76.30, −62.14] | −2.42 [−5.94, +1.59] | Missed |
| Qwen2-Audio | Blind+ − Matched+ | −10.55 [−17.58, −4.09] | +56.56 [+49.40, +63.32] | Missed |
| Qwen2-Audio | Blind+ − selected | −3.13 [−11.67, +5.44] | +54.35 [+47.33, +60.98] | — |
| Qwen2-Audio | Blind+ − Fixed | −8.93 [−15.21, −3.36] | −8.93 [−15.21, −3.36] | — |
| MiDashengLM | Omit − Matched+ | −59.58 [−65.81, −53.33] | +1.58 [−2.38, +5.82] | Missed |
| MiDashengLM | Blind+ − Matched+ | −47.37 [−57.19, −35.76] | +13.79 [+4.13, +25.07] | Missed |
| MiDashengLM | Blind+ − selected | −47.37 [−57.19, −35.76] | +13.79 [+4.13, +25.07] | — |
| MiDashengLM | Blind+ − Fixed | −52.50 [−63.23, −40.49] | −52.50 [−63.23, −40.49] | — |

Repair versus Matched+ requires lower limits of at least −5 on ΔM, above zero on ΔP and above 50% on single follow-up accuracy. Other rows are contrasts only. The training comparison below fixes the absence of a question at ingestion and measures what is gained by refitting. Matching Fixed requires the lower limit on Blind+ minus Fixed P to reach −5 and original retention against Matched+. See the [main study](mix_study.md) for Fixed's own retention.

| Reader | Sample | Blind+ − Omit | Positive | Repair | Match and retain |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | All 48 | +58.98 [+51.38, +65.94] | Met | Missed | Missed |
| Qwen2-Audio | Six fits | +57.60 [+50.85, +64.48] | Met | Missed | Missed |
| Qwen2-Audio | First 32 | +59.92 [+51.52, +68.01] | Met | Missed | Missed |
| Qwen2-Audio | Equal names | +60.08 [+49.71, +69.66] | Met | Missed | Missed |
| MiDashengLM | All 48 | +12.21 [+5.73, +20.05] | Met | Missed | Missed |
| MiDashengLM | Six fits | +13.69 [+7.36, +20.79] | Met | Missed | Missed |
| MiDashengLM | First 32 | +12.42 [+5.16, +21.13] | Met | Missed | Missed |
| MiDashengLM | Equal names | +13.14 [+3.85, +24.68] | Met | Missed | Missed |

Across both readers, dropping the question on its own **missed** the repair criteria. Blind+ **missed** them. Retraining **met** the positive-gain criterion. Blind+ **missed** the criterion for matching Fixed while retaining M. Omitting the question also shortens the writing sequence. These comparisons do not isolate a semantic effect at fixed internal positions or address the natural-recording task.

Blind+ adds six fits per reader, each using 448 updates. Total training hours exclude loading and evaluation. Qwen2-Audio 1.25, MiDashengLM 0.76. Omit requires no fitting. The [test lock](evidence/mix/blind/lock.json) binds the two control conditions to the original seven-recipe test. The [numerical record](evidence/mix/blind/results.json) includes both sampling schemes and all training runs.
