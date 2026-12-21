# Can an early audio writer learn to handle a change of question?

[Design](mix_protocol.md) · [Exposure lock](evidence/mix/design.json) · [Test lock](evidence/mix/lock.json) · [Controlled estimates](evidence/mix/results.json) · [Natural estimates](evidence/mix/natural.json)

On each recording an early writer stores four vectors using a question stem. The reader then gets one record and one prompt. M requires both recordings correct when the writing question matches the prompt. P requires both correct when the writer saw a question about the other sound. Fixed uses one question-independent record, so M and P coincide. Percentages give levels. Differences are percentage points. Intervals are pointwise 95% percentile intervals.

## The decision on 48 new quartets

| Reader | Selected | ΔM vs zero | ΔP vs zero | Repair | Fixed − selected P | Match and retain |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio | 25% | −7.42 [−15.83, −1.48] | +2.21 [+0.06, +4.91] | Missed | +63.28 [+57.59, +69.01] | Missed |
| MiDashengLM | 0% | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | Missed | +66.29 [+60.16, +72.41] | Missed |

Repair requires a positive lower limit on ΔP against the zero endpoint, a lower limit of at least −5 points on ΔM, and follow-up single accuracy above 50% at the lower limit. Matching Fixed while retaining M requires the lower limit on selected P minus Fixed P to reach −5 and retention against zero. A missed criterion can reflect uncertainty. The last column does not require a gain over zero.

The two-reader decisions are **Missed** for repair, **Missed** for matching and retaining, and **Met** for replacing the selected writer with Fixed under the same three repair criteria.

To hold the writer architecture constant, see [omission versus retraining](mix_blind_results.md). A [post hoc change-rate check](mix_use.md) separately asks how often users would need to change questions for Fixed to lead all seven recipes.

## What changed in training

Only the stem supplied to the early writer changes. Cross-slot quartets cover all four truth combinations equally. Both backbones use the same index sequence. Within each backbone and seed, initial tensors, recordings, answer orders, reader prompts, targets, optimization and the number of updates are held fixed. Zero is the archived Matched+ fit. Fixed differs in architecture and optimization.

The [finer development grid](mix_between_results.md) checks three intermediate fractions after the first five Qwen pilot results. Its selection, costs and outcomes are separate from this seven-recipe test.

The development rule maximizes P on 32 quartets at seed 17 subject to M within five points of zero or better. The separate compromise maximizes min(M, P). Both choices break ties by M and then by smaller fraction. Primary results average fits 23, 41, 53, 67 and 79. No votes are combined at inference.

The test uses 192 new source IDs with 192 distinct uploaders and 24 names. The five most frequent names account for 88/192 sources. 43 uploaders contributed other recordings to the previous 40 quartets. The first 32 exclude those uploaders. Only 3 uploaders are absent from the wider archive. The recordings are new. These tests do not establish transfer to new uploader populations.

Whole quartets are sampled together across systems in 20,000 draws. Crossed intervals additionally sample training fits, paired across early recipes and independent for Fixed comparisons. Each decision requires both quartet-only and crossed limits. Equal-name sensitivity uses fixed inverse frequencies of the target names and renormalizes within every draw. The [linear bound](mix_frontier.md) covers every fixed mixture of the seven recipes that retains M in expectation. It does not cover routing on individual items. Check Fixed’s own retention separately.

## Qwen2-Audio

### Development choice

| Cross-slot | Exposures changed | M | P | Single | 100S | Role |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 0 | 78.13 | 5.08 | 50.10 | +76.76 | — |
| 6.25% | 672 | 77.54 | 5.08 | 49.85 | +76.56 | — |
| 12.5% | 1344 | 78.13 | 5.47 | 50.05 | +73.83 | — |
| 25% | 2688 | 74.22 | 7.71 | 50.63 | +67.38 | selected |
| 50% | 5376 | 61.33 | 59.57 | 79.44 | +0.59 | compromise |
| 75% | 8064 | 49.61 | 57.03 | 78.03 | +0.98 | — |
| 100% | 10752 | 45.12 | 66.60 | 82.96 | +0.39 | — |

### Test estimates

| Cross-slot | M | P | Single | 100S | Repeat | G | J | P for each of the five fits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 73.85 | 6.74 | 50.07 | +70.29 | 96.41 | +67.11 | +10.47 | 6.12, 6.45, 6.84, 6.18, 8.14 |
| 6.25% | 71.30 | 7.15 | 50.12 | +68.10 | 96.77 | +64.15 | +10.03 | 7.29, 7.49, 7.88, 5.53, 7.55 |
| 12.5% | 70.21 | 7.58 | 50.08 | +67.27 | 96.41 | +62.63 | +10.05 | 7.81, 7.16, 8.33, 7.62, 6.97 |
| 25% | 66.43 | 8.96 | 51.26 | +55.03 | 92.06 | +57.47 | +13.65 | 8.33, 7.68, 8.59, 12.83, 7.36 |
| 50% | 56.33 | 25.10 | 60.28 | +29.43 | 78.78 | +31.22 | +6.98 | 6.97, 8.59, 38.48, 43.03, 28.45 |
| 75% | 39.32 | 45.16 | 70.94 | +1.02 | 55.49 | −5.83 | −4.22 | 60.35, 26.69, 46.29, 37.17, 55.27 |
| 100% | 22.16 | 36.89 | 67.03 | +0.55 | 60.79 | −14.73 | −10.86 | 54.17, 6.64, 63.28, 12.37, 47.98 |
| Fixed | 72.24 | 72.24 | 85.77 | 0.00 | 50.21 | 0.00 | 0.00 | 73.44, 73.05, 71.88, 72.40, 70.44 |

Single is follow-up single-question accuracy. Repeat is agreement with the reply to the earlier question. 100S measures the difference between the two full directional grid rates. G and J compare different writing questions within a fit.

### Decisions

| Contrast | Draw | ΔM | ΔP | Single of first system | Missed criteria |
|---|---:|---:|---:|---:|---:|
| Selected − zero | Quartets | −7.42 [−9.30, −5.55] | +2.21 [+1.24, +3.14] | +51.26 [+50.95, +51.56] | M |
| Selected − zero | Paired fits | −7.42 [−15.83, −1.48] | +2.21 [+0.06, +4.91] | +51.26 [+50.29, +52.68] | M |
| Fixed − selected | Quartets | +5.81 [+2.71, +8.98] | +63.28 [+58.06, +68.58] | +85.77 [+83.29, +88.23] | None |
| Fixed − selected | Independent fits | +5.81 [−1.02, +14.12] | +63.28 [+57.59, +69.01] | +85.77 [+83.20, +88.33] | None |
| Fixed − zero | Quartets | −1.61 [−4.71, +1.51] | +65.49 [+59.92, +71.11] | +85.77 [+83.29, +88.23] | None |
| Fixed − zero | Independent fits | −1.61 [−5.73, +2.58] | +65.49 [+59.70, +71.22] | +85.77 [+83.20, +88.33] | M |
| Compromise − zero | Quartets | −17.53 [−19.53, −15.52] | +18.36 [+16.25, +20.38] | +60.28 [+59.48, +61.07] | M |
| Compromise − zero | Paired fits | −17.53 [−28.67, −5.57] | +18.36 [+5.30, +31.56] | +60.28 [+52.71, +67.78] | M |
| Fixed − compromise | Quartets | +15.91 [+12.42, +19.43] | +47.14 [+42.76, +51.55] | +85.77 [+83.29, +88.23] | None |
| Fixed − compromise | Independent fits | +15.91 [+5.03, +26.38] | +47.14 [+33.62, +61.00] | +85.77 [+83.20, +88.33] | None |

### Sensitivity to the sample and fit coupling

| Sensitivity | Selected ΔM | Selected ΔP | Fixed − selected M | Fixed − selected P | Repair | Replacement |
|---|---:|---:|---:|---:|---:|---:|
| 48, five fits | −7.42 [−15.83, −1.48] | +2.21 [+0.06, +4.91] | +5.81 [−1.02, +14.12] | +63.28 [+57.59, +69.01] | Missed | Met |
| 48, six fits | −6.36 [−13.82, −1.17] | +1.94 [+0.05, +4.25] | +5.03 [−1.26, +12.65] | +64.05 [+58.39, +69.73] | Missed | Met |
| First 32, five fits | −7.19 [−15.63, −1.13] | +2.30 [+0.02, +4.96] | +6.33 [−0.94, +14.73] | +63.52 [+56.50, +70.39] | Missed | Met |
| Equal names, five fits | −8.34 [−19.72, −0.79] | +0.20 [−3.39, +4.29] | +7.41 [−1.31, +18.94] | +63.91 [+55.13, +72.18] | Missed | Met |
| Selected − zero, independent fits | −7.42 [−15.68, −0.86] | +2.21 [+0.27, +4.61] | — | — | Missed | — |
| Fixed − selected, paired fits | — | — | +5.81 [−1.02, +14.01] | +63.28 [+57.66, +68.89] | — | Met |

### Could another fraction close the gap?

The development penalty is λ = 277/86. Each row gives Fixed P minus the penalized early score Pₖ + λ(Mₖ − M₀ + 5), in points.

| Cross-slot | Quartets only | Quartets and fits |
|---|---:|---:|
| 0% | +49.39 [+43.82, +55.00] | +49.39 [+43.60, +55.12] |
| 6.25% | +57.21 [+50.38, +63.56] | +57.21 [+44.66, +69.97] |
| 12.5% | +60.30 [+53.73, +66.53] | +60.30 [+44.21, +78.02] |
| 25% | +71.08 [+63.67, +78.17] | +71.08 [+51.08, +98.20] |
| 50% | +87.48 [+78.69, +96.18] | +87.48 [+52.60, +124.07] |
| 75% | +122.20 [+107.73, +136.86] | +122.20 [+90.72, +154.51] |
| 100% | +185.75 [+169.42, +201.97] | +185.75 [+128.03, +245.67] |

The smallest estimated gap is **+49.39 pp**. The minimum lower limits are +43.82 and +43.60 pp. Positive under both schemes — Met. Above five points — Met.

The descriptive optimum under the retention constraint is P = 12.31% (85.52% weight on the 0% recipe and the rest on 75%). Fixed scores 72.24%. This calculation uses the test outcomes, so it measures the tightness of the bound only.

## MiDashengLM

### Development choice

| Cross-slot | Exposures changed | M | P | Single | 100S | Role |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 0 | 77.73 | 6.25 | 50.10 | +68.75 | selected |
| 6.25% | 672 | 77.34 | 4.59 | 49.71 | +72.66 | — |
| 12.5% | 1344 | 73.24 | 4.88 | 50.54 | +71.09 | — |
| 25% | 2688 | 70.31 | 5.37 | 49.56 | +67.38 | — |
| 50% | 5376 | 71.68 | 4.79 | 49.95 | +63.67 | — |
| 75% | 8064 | 48.24 | 8.40 | 49.56 | +27.73 | — |
| 100% | 10752 | 16.02 | 10.84 | 51.51 | +2.54 | compromise |

### Test estimates

| Cross-slot | M | P | Single | 100S | Repeat | G | J | P for each of the five fits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 67.73 | 6.58 | 50.10 | +61.51 | 94.93 | +61.16 | +10.26 | 6.58, 6.18, 7.55, 5.73, 6.84 |
| 6.25% | 68.57 | 6.18 | 50.02 | +65.26 | 96.06 | +62.38 | +10.63 | 5.40, 7.62, 6.45, 5.34, 6.12 |
| 12.5% | 65.13 | 6.63 | 50.14 | +56.77 | 91.90 | +58.50 | +12.81 | 7.23, 7.29, 7.36, 5.92, 5.34 |
| 25% | 62.40 | 7.16 | 50.48 | +56.33 | 93.49 | +55.23 | +10.78 | 7.29, 7.23, 8.85, 6.38, 6.05 |
| 50% | 46.07 | 8.36 | 50.02 | +29.61 | 75.50 | +37.71 | +11.35 | 8.07, 10.09, 8.53, 5.79, 9.31 |
| 75% | 27.84 | 8.59 | 50.64 | +12.71 | 74.47 | +19.24 | +7.66 | 8.53, 5.40, 10.87, 8.66, 9.51 |
| 100% | 8.78 | 8.36 | 50.66 | +0.18 | 73.89 | +0.42 | +1.77 | 10.22, 10.55, 5.34, 5.60, 10.09 |
| Fixed | 72.86 | 72.86 | 86.02 | 0.00 | 49.97 | 0.00 | 0.00 | 72.66, 72.66, 72.14, 74.22, 72.66 |

Single is follow-up single-question accuracy. Repeat is agreement with the reply to the earlier question. 100S measures the difference between the two full directional grid rates. G and J compare different writing questions within a fit.

### Decisions

| Contrast | Draw | ΔM | ΔP | Single of first system | Missed criteria |
|---|---:|---:|---:|---:|---:|
| Selected − zero | Quartets | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +50.10 [+49.80, +50.40] | P, single |
| Selected − zero | Paired fits | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +50.10 [+49.65, +50.55] | P, single |
| Fixed − selected | Quartets | +5.13 [+2.24, +8.05] | +66.29 [+60.31, +72.25] | +86.02 [+83.22, +88.80] | None |
| Fixed − selected | Independent fits | +5.13 [+1.12, +9.19] | +66.29 [+60.16, +72.41] | +86.02 [+83.15, +88.87] | None |
| Fixed − zero | Quartets | +5.13 [+2.24, +8.05] | +66.29 [+60.31, +72.25] | +86.02 [+83.22, +88.80] | None |
| Fixed − zero | Independent fits | +5.13 [+1.12, +9.19] | +66.29 [+60.16, +72.41] | +86.02 [+83.15, +88.87] | None |
| Compromise − zero | Quartets | −58.96 [−64.17, −53.75] | +1.78 [+0.16, +3.39] | +50.66 [+50.07, +51.25] | M |
| Compromise − zero | Paired fits | −58.96 [−64.92, −52.92] | +1.78 [−1.16, +4.56] | +50.66 [+49.73, +51.61] | M, P, single |
| Fixed − compromise | Quartets | +64.09 [+58.83, +69.32] | +64.51 [+59.23, +69.69] | +86.02 [+83.22, +88.80] | None |
| Fixed − compromise | Independent fits | +64.09 [+58.31, +69.97] | +64.51 [+58.80, +70.29] | +86.02 [+83.15, +88.87] | None |

### Sensitivity to the sample and fit coupling

| Sensitivity | Selected ΔM | Selected ΔP | Fixed − selected M | Fixed − selected P | Repair | Replacement |
|---|---:|---:|---:|---:|---:|---:|
| 48, five fits | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +5.13 [+1.12, +9.19] | +66.29 [+60.16, +72.41] | Missed | Met |
| 48, six fits | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +4.82 [+1.17, +8.68] | +66.12 [+59.96, +72.34] | Missed | Met |
| First 32, five fits | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +5.82 [+1.29, +10.66] | +70.04 [+62.42, +77.38] | Missed | Met |
| Equal names, five fits | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +5.81 [+1.54, +10.02] | +65.68 [+56.20, +74.75] | Missed | Met |
| Fixed − selected, paired fits | — | — | +5.13 [+1.38, +9.04] | +66.29 [+60.13, +72.45] | — | Met |

### Could another fraction close the gap?

The development penalty is λ = 47/632. Each row gives Fixed P minus the penalized early score Pₖ + λ(Mₖ − M₀ + 5), in points.

| Cross-slot | Quartets only | Quartets and fits |
|---|---:|---:|
| 0% | +65.92 [+59.94, +71.88] | +65.92 [+59.78, +72.04] |
| 6.25% | +66.25 [+60.19, +72.33] | +66.25 [+60.05, +72.46] |
| 12.5% | +66.06 [+60.21, +71.91] | +66.06 [+60.12, +72.07] |
| 25% | +65.73 [+59.84, +71.64] | +65.73 [+59.68, +71.85] |
| 50% | +65.74 [+59.96, +71.55] | +65.74 [+59.70, +71.84] |
| 75% | +66.87 [+61.03, +72.71] | +66.87 [+60.67, +73.10] |
| 100% | +68.52 [+62.94, +74.04] | +68.52 [+62.50, +74.56] |

The smallest estimated gap is **+65.73 pp**. The minimum lower limits are +59.84 and +59.68 pp. Positive under both schemes — Met. Above five points — Met.

The descriptive optimum under the retention constraint is P = 7.12% (6.34% weight on the 0% recipe and the rest on 25%). Fixed scores 72.86%. This calculation uses the test outcomes, so it measures the tightness of the bound only.

## Independent recordings for the Cued intervention

| Reader, quartets | M | P | 100S | G | Outside E | J | Primary |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio, 40 | 62.08 | 27.15 | +3.83 | +34.93 [+29.70, +40.14] | +28.88 [+23.55, +34.21] | +20.89 [+16.28, +25.70] | Met |
| MiDashengLM, 40 | 67.42 | 63.68 | −0.29 | +3.74 [+0.52, +6.80] | +3.23 [+0.20, +6.07] | −0.13 [−2.60, +2.16] | Met |
| Qwen2-Audio, 48 | 65.93 | 31.08 | +5.36 | +34.85 [+28.83, +41.15] | +27.59 [+21.92, +33.68] | +18.62 [+14.43, +23.11] | Met |
| MiDashengLM, 48 | 70.81 | 65.64 | −0.26 | +5.18 [+2.21, +8.41] | +5.13 [+2.27, +8.25] | +1.19 [−0.72, +3.52] | Met |

Each interval resamples quartets and six frozen Cued fits. E marks a full following or reversing grid on either recording. I marks an unchanged answer to the target across both earlier questions on each recording. J is the contribution from I, wins minus losses per **all** trials. The rest outside E can still change with the earlier question. The primary test requires positive lower limits on G and the contribution outside E under both sampling schemes.

| Reader, quartets | Equal names | Omit fit 17 | Omissions with lower ≤ 0 | First 32 |
|---|---:|---:|---:|---:|
| Qwen2-Audio, 40 | +24.39 [+17.73, +31.78] | +27.75 [+22.38, +33.03] | 0/6 | — |
| MiDashengLM, 40 | +1.44 [−1.96, +4.91] | +3.13 [−0.23, +6.16] | 5/6 | — |
| Qwen2-Audio, 48 | +26.80 [+20.68, +33.55] | +26.81 [+21.00, +32.93] | 0/6 | +25.99 [+19.21, +33.40] |
| MiDashengLM, 48 | +4.88 [+1.00, +8.98] | +5.21 [+1.88, +8.85] | 0/6 | +5.35 [+2.41, +8.59] |

These sensitivities concern the contribution outside E. Each omission leaves five fits. A lower limit at or below zero means that the directional criterion was missed. The six omissions share data. They are not six independent experiments.

<details><summary>Every leave-one-fit comparison</summary>

| Reader, quartets | Omit | G | Outside E | J |
|---|---:|---:|---:|---:|
| Qwen2-Audio, 40 | 17 | +34.03 [+28.80, +39.27] | +27.75 [+22.38, +33.03] | +20.31 [+15.63, +25.19] |
| Qwen2-Audio, 40 | 23 | +34.67 [+29.17, +40.25] | +28.13 [+22.47, +33.89] | +20.34 [+15.59, +25.31] |
| Qwen2-Audio, 40 | 41 | +34.83 [+29.33, +40.36] | +28.97 [+23.11, +34.77] | +21.16 [+16.25, +26.22] |
| Qwen2-Audio, 40 | 53 | +35.31 [+29.81, +40.88] | +29.78 [+24.27, +35.27] | +21.22 [+16.28, +26.31] |
| Qwen2-Audio, 40 | 67 | +35.42 [+30.03, +40.84] | +29.16 [+23.41, +34.88] | +20.75 [+15.78, +25.91] |
| Qwen2-Audio, 40 | 79 | +35.34 [+29.98, +40.75] | +29.50 [+23.92, +35.13] | +21.53 [+16.81, +26.50] |
| MiDashengLM, 40 | 17 | +3.61 [+0.05, +6.94] | +3.13 [−0.23, +6.16] | −0.25 [−3.00, +2.19] |
| MiDashengLM, 40 | 23 | +4.41 [+1.55, +7.31] | +3.83 [+1.11, +6.50] | +0.25 [−2.13, +2.50] |
| MiDashengLM, 40 | 41 | +3.38 [−0.13, +6.55] | +2.91 [−0.42, +5.86] | −0.19 [−2.84, +2.22] |
| MiDashengLM, 40 | 53 | +3.39 [−0.11, +6.50] | +2.97 [−0.38, +5.91] | −0.38 [−3.00, +1.94] |
| MiDashengLM, 40 | 67 | +4.00 [+0.34, +7.23] | +3.42 [−0.06, +6.41] | −0.16 [−2.91, +2.25] |
| MiDashengLM, 40 | 79 | +3.64 [−0.03, +6.92] | +3.13 [−0.39, +6.16] | −0.06 [−2.75, +2.28] |
| Qwen2-Audio, 48 | 17 | +34.56 [+28.40, +41.12] | +26.81 [+21.00, +32.93] | +18.33 [+14.01, +22.99] |
| Qwen2-Audio, 48 | 23 | +35.35 [+29.00, +42.01] | +27.17 [+21.08, +33.74] | +18.31 [+13.85, +23.18] |
| Qwen2-Audio, 48 | 41 | +33.20 [+27.73, +38.78] | +26.35 [+20.86, +32.20] | +17.71 [+13.67, +21.90] |
| Qwen2-Audio, 48 | 53 | +35.07 [+28.50, +41.97] | +28.26 [+21.89, +34.70] | +18.80 [+14.14, +23.78] |
| Qwen2-Audio, 48 | 67 | +35.55 [+29.31, +42.07] | +28.65 [+22.81, +34.74] | +19.27 [+14.92, +23.91] |
| Qwen2-Audio, 48 | 79 | +35.39 [+29.00, +42.04] | +28.32 [+22.17, +34.66] | +19.30 [+14.92, +23.96] |
| MiDashengLM, 48 | 17 | +5.26 [+1.84, +9.08] | +5.21 [+1.88, +8.85] | +1.33 [−0.91, +4.01] |
| MiDashengLM, 48 | 23 | +5.64 [+2.58, +9.15] | +5.55 [+2.54, +8.92] | +1.46 [−0.57, +3.98] |
| MiDashengLM, 48 | 41 | +4.92 [+1.67, +8.58] | +4.86 [+1.69, +8.35] | +0.78 [−1.15, +3.31] |
| MiDashengLM, 48 | 53 | +5.36 [+1.88, +9.08] | +5.30 [+1.90, +8.88] | +1.51 [−0.76, +4.11] |
| MiDashengLM, 48 | 67 | +5.76 [+2.66, +9.22] | +5.73 [+2.79, +8.97] | +1.54 [−0.57, +4.06] |
| MiDashengLM, 48 | 79 | +4.11 [+1.48, +6.68] | +4.15 [+1.55, +6.69] | +0.55 [−1.15, +2.55] |

We also integrate the full empirical bootstrap distribution by polynomial convolution, conditional on every set of fit counts. The six right columns give the lower endpoint outside E when omitting that fit. Discrete percentiles use the first value whose cumulative probability reaches the given level. This checks Monte Carlo precision. It leaves the original decision rules and limited number of fits unchanged.

| Reader, quartets | 20,000 draws | Full distribution | 17 | 23 | 41 | 53 | 67 | 79 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio, 40 | [+23.55, +34.21] | [+23.52, +34.21] | +22.45 | +22.50 | +23.17 | +24.30 | +23.47 | +23.89 |
| MiDashengLM, 40 | [+0.20, +6.07] | [+0.17, +6.04] | −0.25 | +1.13 | −0.39 | −0.31 | 0.00 | −0.28 |
| Qwen2-Audio, 48 | [+21.92, +33.68] | [+21.88, +33.66] | +21.00 | +21.09 | +20.83 | +21.93 | +22.86 | +22.27 |
| MiDashengLM, 48 | [+2.27, +8.25] | [+2.24, +8.25] | +1.88 | +2.54 | +1.69 | +1.91 | +2.77 | +1.55 |

</details>

### What one more count buys

Let d and q be the proportions of **all** trials where the two earlier prompts give invariant replies and the pair fails or succeeds, respectively. The sharp bounds given M, P, S and d are max(−P, M + d − 1) and min(d, M, 1 + M − 2P − d) in probability units. A positive J follows from these summaries exactly when M + d > 1.

| Reader, quartets | M P S | Add d | Also add q | Condition on target | Observed J |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio, 40 | [−27.15, +53.89] | [+5.65, +43.57] | [+5.65, +43.57] | [+7.94, +35.42] | +20.89 |
| MiDashengLM, 40 | [−32.58, +20.03] | [−7.71, +15.18] | [−7.71, +12.21] | [−7.19, +11.04] | −0.13 |
| Qwen2-Audio, 48 | [−31.08, +51.89] | [+0.74, +34.81] | [+0.74, +34.81] | [+6.05, +29.71] | +18.62 |
| MiDashengLM, 48 | [−29.19, +19.77] | [−6.88, +17.23] | [−6.88, +14.54] | [−6.79, +10.79] | +1.19 |

Brackets here give compatible values in the observed sample, in points. The last interval averages the bounds given M, d and q within each target name at the observed frequencies. The directly observed J uses joint responses.

| Reader, quartets | d | q | Wins on I | Losses on I | M + d − 100, pp |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio, 40 | 43.57 | 13.75 | 23.05 | 2.16 | +5.65 [−2.81, +13.70] |
| MiDashengLM, 40 | 24.87 | 55.21 | 5.00 | 5.13 | −7.71 [−11.30, −4.35] |
| Qwen2-Audio, 48 | 34.81 | 14.21 | 20.10 | 1.48 | +0.74 [−7.23, +8.66] |
| MiDashengLM, 48 | 22.31 | 56.27 | 3.78 | 2.58 | −6.88 [−10.07, −3.88] |

Only the final column in this second table gives a sampling interval. It uses the signed margin, before taking the maximum with −P. A positive empirical lower bound alone does not establish a population gain. See the [sharp construction and counterexample](mix_extension.md) and [exact enumeration](evidence/mix/theory.json).

## Transfer to human questions

| Reader, files | Early writer | M | P | Balanced single | ΔM vs zero | ΔP vs zero |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio, 100 | Baseline | 54.20 | 16.00 | 53.36 | — | — |
| Qwen2-Audio, 100 | Selected | 52.23 | 21.80 | 56.68 | −1.98 [−12.45, +7.28] | +5.80 [−0.53, +13.54] |
| Qwen2-Audio, 100 | Compromise | 49.50 | 28.94 | 60.84 | −4.70 [−13.30, +3.28] | +12.94 [+1.15, +24.76] |
| Qwen2-Audio, 20 | Baseline | 34.00 | 9.58 | 47.63 | — | — |
| Qwen2-Audio, 20 | Selected | 36.33 | 15.75 | 49.63 | +2.33 [−9.50, +12.67] | +6.17 [−1.00, +16.33] |
| Qwen2-Audio, 20 | Compromise | 32.67 | 22.00 | 52.46 | −1.33 [−13.17, +9.67] | +12.42 [−0.25, +27.83] |
| MiDashengLM, 100 | Baseline | 55.75 | 23.38 | 56.05 | — | — |
| MiDashengLM, 100 | Selected | 55.75 | 23.38 | 56.05 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| MiDashengLM, 100 | Compromise | 35.13 | 34.05 | 60.59 | −20.63 [−27.10, −14.20] | +10.68 [+6.73, +15.04] |
| MiDashengLM, 20 | Baseline | 36.67 | 21.58 | 55.08 | — | — |
| MiDashengLM, 20 | Selected | 36.67 | 21.58 | 55.08 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| MiDashengLM, 20 | Compromise | 29.33 | 27.42 | 54.50 | −7.33 [−18.83, +3.50] | +5.83 [−2.42, +14.17] |

Each positive–negative pair shares a natural recording. M allows two writes. P reuses one record written for a third, distinct question. Balanced single averages the positive and negative decisions from those follow-up trials. These are five-fit transfer checks on previously scored files. We used no natural labels to train these writers. Whole exchange pairs and aligned fits are resampled 100,000 times. This task cannot test the two-recording cue decomposition.

#### Repeating the zero endpoint

| Reader, files | Changed decisions | ΔM | ΔP |
|---|---:|---:|---:|
| Qwen2-Audio, 100 | 88/19200 | +0.06 | +0.06 |
| Qwen2-Audio, 20 | 19/3840 | −0.28 | −0.07 |
| MiDashengLM, 100 | 788/19200 | −0.23 | +0.08 |
| MiDashengLM, 20 | 165/3840 | +1.25 | −0.83 |

Changes compare the new zero-endpoint run to the archived Matched+ predictions over all six fits and all prompts and layouts. All effects in the transfer table use the current run as reference.

## Computational cost

| Reader | New fits | Read examples | Updates | Fit hours | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | 36 | 387072 | 16128 | 7.69 | 26847 |
| MiDashengLM | 36 | 387072 | 16128 | 5.00 | 27710 |

The table covers only the main grid. Six further pilot fits for the finer grid and twelve for Blind+ bring the total to 90 new fits, 967,680 labelled exposures, 40,320 updates and 15.77 recorded training hours. The zero fraction, Fixed and Cued reuse archived weights. Omit has no fit of its own.

### What happened during training?

This descriptive check was added after inspecting the optimization traces. It counts correct single prompts as each batch was encountered in epoch two, excluding the pilot. These percentages describe the evolving model on the training data. They cannot replace an evaluation of the final checkpoint. The unstable runs remain in all primary estimates.

| Reader | Cross-slot | 23 | 41 | 53 | 67 | 79 | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio | 0% | 88.78 | 89.23 | 89.92 | 90.40 | 87.59 | 89.23 |
| Qwen2-Audio | 6.25% | 86.27 | 86.55 | 87.43 | 86.83 | 86.72 | 86.72 |
| Qwen2-Audio | 12.5% | 83.04 | 83.71 | 84.60 | 83.58 | 83.00 | 83.58 |
| Qwen2-Audio | 25% | 77.40 | 77.44 | 78.81 | 78.98 | 77.18 | 77.44 |
| Qwen2-Audio | 50% | 60.10 | 61.44 | 69.53 | 70.55 | 68.49 | 68.49 |
| Qwen2-Audio | 75% | 75.48 | 52.99 | 60.19 | 56.58 | 70.15 | 60.19 |
| Qwen2-Audio | 100% | 66.82 | 48.74 | 82.22 | 50.61 | 57.16 | 57.16 |
| MiDashengLM | 0% | 92.02 | 89.32 | 89.10 | 90.94 | 90.51 | 90.51 |
| MiDashengLM | 6.25% | 86.63 | 86.85 | 86.92 | 87.95 | 87.70 | 86.92 |
| MiDashengLM | 12.5% | 69.46 | 83.97 | 83.11 | 84.54 | 83.58 | 83.58 |
| MiDashengLM | 25% | 71.93 | 79.35 | 78.16 | 79.15 | 77.72 | 78.16 |
| MiDashengLM | 50% | 56.40 | 53.96 | 61.46 | 61.79 | 59.91 | 59.91 |
| MiDashengLM | 75% | 51.49 | 51.36 | 52.70 | 54.65 | 54.95 | 52.70 |
| MiDashengLM | 100% | 49.61 | 50.43 | 50.76 | 49.48 | 50.13 | 50.13 |

Each new fit uses 10,752 labelled read examples and 448 updates. The grid incurs extra search cost. Elapsed training hours exclude development scoring, feature preparation, loading, interruptions between checkpoints, and test inference. Peak allocation is cumulative within a training process.

## Reproduction

From the repository root use the Python and NumPy versions in the release. These steps read archived option scores and fit metadata. They require no GPU, recordings or model downloads.

```sh
q=final_event_k4/four_query
export PYTHONPATH="$q:final_event_k4/reuse:final_event_k4/coupling"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$q/mix_lock.py" complete
python3 "$q/mix_theory.py" check
python3 "$q/mix_stats.py" check
python3 "$q/mix_natural.py" check
python3 "$q/mix_law.py" check
python3 "$q/mix_test.py" --complete
python3 "$q/mix_report.py" check
python3 "$q/mix_between.py" check
python3 "$q/mix_between_stats.py" check
python3 "$q/mix_blind.py" check
python3 "$q/mix_blind_stats.py" check
python3 "$q/mix_use.py" check
```

The [earlier study](review_study.md) documents the previous samples, selector and natural supervision controls. The two controlled sets remain separate.
