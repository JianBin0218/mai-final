# How often did the Qwen training failure recur?

[Plan](stability.md) · [Training identity](evidence/review/stability/design.json) · [Weights and training flags locked before scoring](evidence/review/stability/lock.json) · [Estimates](evidence/review/stability/results.json) · [Earlier two-reader study](review_study.md)

We saw one failed Qwen parent in the ten-fit replication. Seed 2015 had 48.64% single-question accuracy during its second epoch, 4.30% paired accuracy on development, and 3.625% on the 100 files after human supervision. The earlier estimate including this fit is +0.59 [−13.84, +10.69] pp. This motivated a separate sample of 30 new fits in each of two families. We never combine these samples.

**The Fixed flag recurred.** In the new sample, Lab minus Matched on original pairs is +4.01 [−3.05, +10.65] pp on the same 100 files. The new sample addresses variability across training runs on fixed data. It cannot add independent recordings or change the original two-model decision.

The unfiltered Qwen sample passes all five criteria on each set. The 100-file lower limit passes −5 pp but misses −3 pp. Its 99% Monte Carlo rank bracket is [−3.146, −2.979] pp, so the −3 decision is close even at 100,000 draws. The bracket quantifies simulation error only. We compare with the 192-mixture Matched reference throughout. This sample does not retest Matched+ or MiDashengLM.

## Detecting a problem during training

A flag requires at most 50% online single-question accuracy across the entire second epoch of balanced mixture training. For Matched we count 768 responses. For Fixed we count 5,376. The flag precedes the conversion to Wide and the four epochs of Lab fitting on 1,888 human answers. No run was filtered. We kept the same epoch choices and trained every Lab descendant. At a 10% failure rate the chance of at least one recurrence in 30 attempts is 95.8%.

| Runs | Training family | Flags | Seeds | Upper 95% | Mean attempts with one retry |
|---|---:|---:|---:|---:|---:|
| New 30 | Matched | 0/30 | None | 9.50% | 1.000 |
| New 30 | Fixed → Wide → Lab | 1/30 | 4124 | 14.86% | 1.033 |
| Earlier 10 | Matched | 0/10 | None | — | 1.000 |
| Earlier 10 | Fixed → Wide → Lab | 1/10 | 2015 | — | 1.100 |

Seed 4124 reached 48.34% during the second epoch and 12.89% on development pairs. On 100 files the compiled Wide writer obtained 4.125%, then Lab obtained 4.750%. Every other Lab fit scored between 62.625% and 70.000%. Supervision left this run far below its peers.

The upper limit inverts the binomial lower tail at 0.05, separately in each family, assuming independent draws from one training procedure with a common flag probability. The earlier ten suggested the rule. A flag is a training statistic and can miss other forms of poor performance.

## All fits, including failures

M allows separate question-aware writes. P uses an earlier question. Wide and Lab each use one record for all questions. Each pair requires both human questions answered correctly on a single recording. We give equal weight to recordings, opposite-label pairs within a recording, both orders of the answer options and both remaining writing cues. These public training and validation recordings do not include the official test split.

| Fits | Files | Matched M | Matched P | Wide | Lab | Raw | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|
| New 30 | 100 balanced | 60.52 | 12.25 | 59.32 | 64.53 | 62.38 | Met all five |
| New 30 | 20 unbalanced | 36.03 | 9.68 | 33.33 | 42.97 | 30.00 | Met all five |
| Earlier 10 | 100 balanced | 59.55 | 14.04 | 55.21 | 60.14 | 62.38 | Missed M |
| Earlier 10 | 20 unbalanced | 36.83 | 10.75 | 30.67 | 37.83 | 30.00 | Missed M |

Scores above are percentages. The next table gives differences in percentage points with pointwise 95% percentile intervals. Draw each whole exchange in common across methods. Resample Matched fits independently of the Wide and Lab lineages, sharing indices within a lineage. Each of 100,000 replicates uses 50 or 10 exchanges and the original number of fits per family. Wide improvement and raw-audio retention are separate checks.

| Fits | Files | Lab − M | Lab − P | Lab − Wide | Lab − Raw |
|---|---:|---:|---:|---:|---:|
| New 30 | 100 balanced | +4.01 [−3.05, +10.65] | +52.28 [+46.01, +57.85] | +5.21 [+1.75, +8.64] | +2.15 [−3.79, +7.13] |
| New 30 | 20 unbalanced | +6.94 [−1.39, +16.53] | +33.29 [+21.00, +45.61] | +9.64 [+2.78, +16.39] | +12.97 [−1.03, +27.25] |
| Earlier 10 | 100 balanced | +0.59 [−13.84, +10.69] | +46.10 [+32.11, +55.91] | +4.93 [+1.14, +9.00] | −2.24 [−16.24, +6.94] |
| Earlier 10 | 20 unbalanced | +1.00 [−11.42, +12.92] | +27.08 [+12.21, +42.21] | +7.17 [+0.50, +13.67] | +7.83 [−8.50, +23.50] |

The five criteria must pass under both resampling schemes. The interval for Lab minus M must start at or above −5 pp. The last four columns give only lower endpoints. Lab must beat P, text alone and its exchanged-record control. Lab single-question accuracy must exceed 50%. The decision uses unrounded values.

| Fits and files | Resampling | Lab − M interval | Lab − P | Lab − text | Lab − swap | Lab single |
|---|---:|---:|---:|---:|---:|---:|
| New 30 · 100 balanced | Swaps | [+0.54, +7.52] | +48.16 | +39.68 | +25.71 | 78.28 |
| New 30 · 100 balanced | Swaps and fits | [−3.05, +10.65] | +46.01 | +38.00 | +25.28 | 77.32 |
| New 30 · 20 unbalanced | Swaps | [−0.03, +15.58] | +21.38 | +24.58 | +12.28 | 57.65 |
| New 30 · 20 unbalanced | Swaps and fits | [−1.39, +16.53] | +21.00 | +24.19 | +11.97 | 57.48 |
| Earlier 10 · 100 balanced | Swaps | [−2.85, +4.09] | +42.29 | +35.55 | +24.00 | 76.06 |
| Earlier 10 · 100 balanced | Swaps and fits | [−13.84, +10.69] | +32.11 | +26.23 | +20.96 | 71.29 |
| Earlier 10 · 20 unbalanced | Swaps | [−6.58, +9.75] | +14.79 | +19.42 | +8.92 | 55.00 |
| Earlier 10 · 20 unbalanced | Swaps and fits | [−11.42, +12.92] | +12.21 | +16.58 | +7.25 | 54.44 |

All new fits, writing and reads used an RTX A6000. The 100- and 20-file subsets use the same projected features as the ten-fit run, checked byte for byte. A separate process reads one serialization and the current prompt. The text and full-audio controls are unchanged. The original ten used Blackwell for retrieval. The [same-record replay](evidence/review/retrieval.json) isolates this difference for the 100 balanced recordings.

## A single retry as a training decision

A trial takes one draw unless its training flag fires. It then accepts a second draw unconditionally. In each family average all ordered pairs of different positions in the sample. Reuse the chosen parent's Lab descendant. If k runs are flagged among n, y is a per-fit score, and ȳ is its mean, the change is (k ȳ − Σ flagged y) / (n − 1). We check this expression against explicit choices for every pair. The expected number of attempts is 1 + k/n. No extra read is allowed.

We resample the n training runs before forming pairs within each bootstrap sample. The 870 ordered pairs from 30 runs are dependent. The shift in the gap is the change in Lab minus the change in the reference. All intervals are in points and include exchanges and fits. We apply this rule retrospectively to the earlier ten only to describe the motivation for the new test.

| Fits and files | Reference | Shift in reference | Shift in Lab | Shift in gap | Gap with one retry |
|---|---:|---:|---:|---:|---:|
| New 30 · 100 balanced | M | 0.00 [0.00, 0.00] | +2.06 [0.00, +6.03] | +2.06 [0.00, +6.03] | +6.07 [+0.48, +11.74] |
| New 30 · 100 balanced | P | 0.00 [0.00, 0.00] | +2.06 [0.00, +6.03] | +2.06 [0.00, +6.03] | +54.34 [+49.79, +58.80] |
| New 30 · 20 unbalanced | M | 0.00 [0.00, 0.00] | +1.28 [0.00, +4.13] | +1.28 [0.00, +4.13] | +8.23 [+0.14, +17.55] |
| New 30 · 20 unbalanced | P | 0.00 [0.00, 0.00] | +1.28 [0.00, +4.13] | +1.28 [0.00, +4.13] | +34.57 [+21.93, +46.88] |
| Earlier 10 · 100 balanced | M | 0.00 [0.00, 0.00] | +6.28 [0.00, +15.14] | +6.28 [0.00, +15.14] | +6.87 [+0.19, +11.78] |
| Earlier 10 · 100 balanced | P | 0.00 [0.00, 0.00] | +6.28 [0.00, +15.14] | +6.28 [0.00, +15.14] | +52.38 [+45.86, +56.84] |
| Earlier 10 · 20 unbalanced | M | 0.00 [0.00, 0.00] | +4.11 [0.00, +10.28] | +4.11 [0.00, +10.28] | +5.11 [−4.69, +14.92] |
| Earlier 10 · 20 unbalanced | P | 0.00 [0.00, 0.00] | +4.11 [0.00, +10.28] | +4.11 [0.00, +10.28] | +31.19 [+16.92, +44.69] |

The estimated shifts below depend on the flagged runs. Always keep the unfiltered estimates above as the main result.

The new estimate of the Lab gain on 100 files is +2.06 [0.00, +6.03] pp. Its interval includes zero. With only one flagged run, a bootstrap sample of 30 runs omits it with probability (29/30)³⁰ = 36.17%. When it is absent the estimated gain is exactly zero. A positive interval for Lab minus Matched after a retry addresses a different question from whether retrying improves Lab.

## Per-fit audit

All entries except seed identifiers are percentages. † marks a training flag. Dev is the parent's paired score on 32 development quartets. Rows align the two lists for display only. Inference keeps the two families independent. The two columns marked Train refer to Matched and Fixed respectively. Wide and Lab share the Fixed seed.

### New 30 runs per family

| Matched seed | Train | M 100 | P 100 | M 20 | P 20 | Fixed seed | Train | Dev | Wide 100 | Lab 100 | Wide 20 | Lab 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3101 | 87.50 | 63.000 | 16.313 | 41.67 | 10.83 | 4101 | 93.08 | 78.71 | 60.000 | 67.500 | 39.17 | 37.50 |
| 3102 | 86.98 | 65.250 | 9.188 | 40.83 | 7.50 | 4102 | 93.66 | 80.27 | 66.125 | 69.375 | 32.50 | 46.67 |
| 3103 | 90.10 | 66.000 | 12.000 | 40.00 | 8.33 | 4103 | 93.34 | 75.20 | 63.375 | 67.000 | 37.50 | 40.83 |
| 3104 | 86.59 | 64.500 | 14.500 | 30.00 | 12.92 | 4104 | 94.35 | 77.15 | 57.875 | 63.375 | 30.83 | 44.17 |
| 3105 | 88.02 | 63.125 | 11.125 | 37.50 | 9.58 | 4105 | 93.14 | 76.56 | 57.750 | 67.625 | 36.67 | 41.67 |
| 3106 | 91.54 | 55.625 | 10.875 | 37.50 | 10.00 | 4106 | 93.82 | 77.15 | 62.750 | 67.125 | 34.17 | 40.83 |
| 3107 | 89.71 | 66.000 | 10.563 | 37.50 | 10.00 | 4107 | 93.55 | 73.24 | 57.875 | 69.375 | 31.67 | 48.33 |
| 3108 | 89.32 | 24.875 | 9.250 | 18.33 | 4.17 | 4108 | 93.34 | 75.98 | 59.250 | 66.750 | 33.33 | 47.50 |
| 3109 | 88.93 | 67.875 | 13.313 | 43.33 | 13.33 | 4109 | 93.27 | 75.78 | 63.750 | 63.625 | 34.17 | 52.50 |
| 3110 | 89.71 | 68.875 | 12.375 | 39.17 | 14.17 | 4110 | 93.40 | 78.91 | 64.125 | 67.875 | 34.17 | 41.67 |
| 3111 | 91.80 | 72.125 | 8.625 | 35.00 | 10.83 | 4111 | 93.90 | 77.15 | 58.625 | 62.875 | 32.50 | 42.50 |
| 3112 | 91.28 | 54.125 | 14.375 | 33.33 | 7.50 | 4112 | 94.16 | 75.98 | 60.000 | 69.000 | 36.67 | 40.00 |
| 3113 | 89.06 | 68.375 | 9.188 | 38.33 | 10.42 | 4113 | 93.75 | 76.76 | 62.750 | 67.375 | 38.33 | 49.17 |
| 3114 | 82.94 | 62.125 | 10.688 | 38.33 | 8.33 | 4114 | 93.34 | 77.73 | 59.750 | 63.125 | 30.00 | 43.33 |
| 3115 | 92.19 | 72.250 | 7.563 | 35.00 | 7.50 | 4115 | 93.62 | 76.37 | 62.750 | 62.625 | 40.00 | 40.00 |
| 3116 | 89.32 | 64.750 | 11.688 | 44.17 | 10.83 | 4116 | 93.90 | 74.22 | 62.875 | 69.375 | 32.50 | 49.17 |
| 3117 | 90.36 | 67.750 | 12.625 | 38.33 | 10.00 | 4117 | 93.60 | 78.32 | 62.500 | 66.500 | 40.83 | 47.50 |
| 3118 | 90.89 | 66.500 | 10.188 | 35.00 | 10.83 | 4118 | 93.68 | 80.47 | 63.125 | 67.375 | 32.50 | 39.17 |
| 3119 | 89.06 | 61.125 | 15.813 | 38.33 | 12.92 | 4119 | 94.01 | 80.47 | 59.750 | 66.625 | 30.00 | 46.67 |
| 3120 | 87.89 | 59.375 | 12.438 | 37.50 | 10.42 | 4120 | 93.62 | 76.95 | 60.750 | 67.500 | 30.00 | 40.00 |
| 3121 | 84.51 | 56.750 | 16.188 | 43.33 | 11.67 | 4121 | 93.17 | 75.00 | 61.625 | 65.625 | 36.67 | 46.67 |
| 3122 | 70.96 | 32.750 | 16.813 | 12.50 | 7.92 | 4122 | 94.01 | 75.20 | 61.875 | 67.250 | 33.33 | 47.50 |
| 3123 | 90.10 | 34.125 | 10.188 | 26.67 | 4.17 | 4123 | 93.49 | 77.54 | 56.125 | 66.875 | 38.33 | 44.17 |
| 3124 | 90.23 | 65.750 | 13.063 | 38.33 | 14.58 | 4124† | 48.34 | 12.89 | 4.125 | 4.750 | 5.00 | 5.83 |
| 3125 | 88.28 | 64.375 | 10.750 | 41.67 | 7.92 | 4125 | 93.15 | 78.32 | 61.375 | 66.500 | 33.33 | 42.50 |
| 3126 | 91.67 | 65.000 | 11.375 | 43.33 | 7.92 | 4126 | 93.27 | 78.91 | 57.625 | 70.000 | 33.33 | 45.00 |
| 3127 | 89.71 | 67.750 | 11.875 | 35.83 | 5.83 | 4127 | 93.86 | 73.05 | 64.125 | 66.125 | 35.00 | 45.00 |
| 3128 | 86.33 | 61.750 | 16.000 | 39.17 | 9.17 | 4128 | 93.94 | 77.15 | 61.750 | 66.000 | 37.50 | 42.50 |
| 3129 | 85.03 | 42.500 | 18.875 | 24.17 | 12.50 | 4129 | 93.62 | 80.08 | 63.000 | 67.875 | 32.50 | 45.83 |
| 3130 | 91.15 | 71.125 | 9.813 | 36.67 | 8.33 | 4130 | 93.79 | 75.98 | 62.125 | 62.875 | 27.50 | 45.00 |

### Earlier ten runs per family

| Matched seed | Train | M 100 | P 100 | M 20 | P 20 | Fixed seed | Train | Dev | Wide 100 | Lab 100 | Wide 20 | Lab 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1009 | 91.02 | 63.000 | 11.938 | 41.67 | 8.33 | 2009 | 94.18 | 77.34 | 58.875 | 63.750 | 32.50 | 38.33 |
| 1010 | 86.59 | 54.625 | 15.125 | 37.50 | 11.25 | 2010 | 93.90 | 76.56 | 59.250 | 66.500 | 32.50 | 40.00 |
| 1011 | 91.15 | 64.250 | 14.688 | 37.50 | 9.17 | 2011 | 93.06 | 74.80 | 61.875 | 63.250 | 34.17 | 35.00 |
| 1012 | 89.32 | 60.125 | 14.375 | 38.33 | 10.42 | 2012 | 93.08 | 75.98 | 60.500 | 68.000 | 35.00 | 45.83 |
| 1013 | 88.41 | 62.875 | 12.313 | 33.33 | 8.75 | 2013 | 92.75 | 77.34 | 60.250 | 69.375 | 31.67 | 46.67 |
| 1014 | 88.54 | 58.875 | 14.125 | 38.33 | 9.58 | 2014 | 93.99 | 75.98 | 60.750 | 67.250 | 38.33 | 43.33 |
| 1015 | 90.36 | 64.000 | 13.500 | 40.83 | 12.08 | 2015† | 48.64 | 4.30 | 3.875 | 3.625 | 4.17 | 0.83 |
| 1016 | 91.28 | 48.000 | 16.438 | 33.33 | 15.00 | 2016 | 94.07 | 78.32 | 61.000 | 66.125 | 28.33 | 40.83 |
| 1017 | 89.84 | 61.125 | 9.375 | 34.17 | 9.17 | 2017 | 93.14 | 79.10 | 64.250 | 66.375 | 35.00 | 46.67 |
| 1018 | 79.82 | 58.625 | 18.500 | 33.33 | 13.75 | 2018 | 93.73 | 77.93 | 61.500 | 67.125 | 35.00 | 40.83 |

## CPU replay

After restoring the [score archive](README.md), run the following from the repository root.

~~~sh
q=final_event_k4/four_query
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0-3 python3 -B "$q/review_stability.py" check
taskset -c 0-3 python3 -B "$q/stability_scores.py" complete
taskset -c 0-3 python3 -B "$q/stability_scores.py" audit
taskset -c 0-3 python3 -B "$q/stability_report.py" check
~~~
