# Does a finer training grid change the choice?

We added three fractions after seeing the first five Qwen development points. The [refinement plan](mix_between.md) keeps the [seven-recipe study](mix_study.md) intact. On 32 development quartets with fit 17, maximize follow-up paired accuracy P subject to original paired accuracy M within five points of Matched+. Resolve ties by higher M and then by lower cross-slot exposure.

| Reader | Fraction | M | M floor | P | Single | 100S | Eligible |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio | 31.25% | 76.76 | 73.13 | 7.32 | 50.78 | +65.63 | Yes |
| Qwen2-Audio | 37.5% | 54.30 | 73.13 | 30.96 | 64.01 | +8.59 | No |
| Qwen2-Audio | 43.75% | 55.86 | 73.13 | 50.78 | 74.76 | +4.10 | No |
| MiDashengLM | 31.25% | 68.75 | 72.73 | 4.00 | 49.27 | +65.04 | No |
| MiDashengLM | 37.5% | 57.81 | 72.73 | 7.32 | 49.85 | +46.48 | No |
| MiDashengLM | 43.75% | 73.24 | 72.73 | 4.69 | 50.15 | +67.38 | Yes |

| Reader | Seven choices | Ten choices | Test M | Test P | Single | 100S |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio | 25% | 25% | 66.43 | 8.96 | 51.26 | +55.03 |
| MiDashengLM | 0% | 0% | 67.73 | 6.58 | 50.10 | +61.51 |

| Reader | Contrast | ΔM | ΔP | Single of first (%) | All criteria |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | Expanded − Matched+ | −7.42 [−15.83, −1.48] | +2.21 [+0.06, +4.91] | +51.26 [+50.29, +52.68] | Missed |
| Qwen2-Audio | Fixed − expanded | +5.81 [−1.02, +14.12] | +63.28 [+57.59, +69.01] | +85.77 [+83.20, +88.33] | Met |
| MiDashengLM | Expanded − Matched+ | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +50.10 [+49.65, +50.55] | Missed |
| MiDashengLM | Fixed − expanded | +5.13 [+1.12, +9.19] | +66.29 [+60.16, +72.41] | +86.02 [+83.15, +88.87] | Met |

The selected fraction stayed the same for Qwen2-Audio and MiDashengLM. All of the corresponding estimates and intervals reproduce the original comparisons exactly.

Test comparisons reuse the same 48 quartets and the five fits excluding seed 17. Differences are in percentage points. Pointwise 95% intervals use 20,000 draws of quartets and fits, paired within the early writer family and independent between families. The last column requires ΔM ≥ −5, ΔP > 0 and single follow-up accuracy above 50% at the lower limits under both quartet-only and crossed resampling. This analysis checks how the development choice changes. It gives no independent test replication or bound for an untested fraction.

## Additional training cost

| Reader | Fits | Read examples | Updates | Training hours |
|---|---:|---:|---:|---:|
| Qwen2-Audio | 3 | 32256 | 1344 | 0.64 |
| MiDashengLM | 3 | 32256 | 1344 | 0.42 |

These counts are additional to the 36 new fits per reader in the main grid. Training hours exclude model loading, development and test evaluation.

The [numerical record](evidence/mix/between/results.json) includes per-fit levels and alternative fit coupling. The [lock](evidence/mix/between/lock.json) binds the choices and any additional weights to the primary experiment.
