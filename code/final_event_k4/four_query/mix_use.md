# When does reusing a static record pay off?

**Post hoc sensitivity.** We added this calculation after inspecting Qwen's new results. It reweights existing predictions and changes no writer, selection or decision in the [primary test](mix_study.md). Consider a request that repeats the writing question with probability 1 − x and concerns the other sound with probability x. The trial distribution within each type stays fixed. We analyze two scoring units separately. A paired success requires correct answers on both recordings. A single success scores just one answer.

Write F for the score of Fixed, and Mₖ and Pₖ for original and follow-up success under early recipe k. For either scoring unit the gap is gₖ(x) = F − (1 − x)Mₖ − xPₖ. To beat every recipe throughout the range from x to 1, require gₖ(x) and gₖ(1) both strictly positive for all seven k. These two endpoint tests suffice because every gap is affine. This also covers any fixed lottery over the recipes. It excludes item-specific choices, switching after seeing the question type, other training fractions and the no-stem controls. It assigns no costs to latency, errors of different types or training.

Within each draw all seven comparisons share the sampled quartets. The crossed analysis draws fits jointly for the seven early recipes and independently for Fixed. In each column find the smallest *whole percentage* meeting the criterion for that share **and every higher share**. The first column uses observed means. The two resampling columns require at least 19,500 of 20,000 entire draws. A dash means no such percentage, even at 100%. The resample frequency is descriptive. It gives neither a population confidence level nor the probability of superiority on a new recording.

| Reader | Sample | Unit | Observed | Quartets | Quartets + fits | Draws at 100% |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio | 48 quartets | Pair | 3% | 7% | 9% | 20000 |
| Qwen2-Audio | 48 quartets | Single | 3% | 8% | 9% | 20000 |
| MiDashengLM | 48 quartets | Pair | 0% | 0% | 0% | 20000 |
| MiDashengLM | 48 quartets | Single | 0% | 0% | 1% | 20000 |
| Qwen2-Audio | Six fits | Pair | 2% | 7% | 8% | 20000 |
| Qwen2-Audio | Six fits | Single | 3% | 7% | 8% | 20000 |
| MiDashengLM | Six fits | Pair | 0% | 0% | 0% | 20000 |
| MiDashengLM | Six fits | Single | 0% | 0% | 0% | 20000 |
| Qwen2-Audio | Equal names | Pair | 2% | 9% | 10% | 20000 |
| Qwen2-Audio | Equal names | Single | 2% | 9% | 10% | 20000 |
| MiDashengLM | Equal names | Pair | 0% | 0% | 1% | 20000 |
| MiDashengLM | Equal names | Single | 0% | 0% | 1% | 20000 |
| Qwen2-Audio | First 32 | Pair | 2% | 7% | 8% | 20000 |
| Qwen2-Audio | First 32 | Single | 2% | 8% | 9% | 20000 |
| MiDashengLM | First 32 | Pair | 0% | 0% | 0% | 20000 |
| MiDashengLM | First 32 | Single | 0% | 0% | 1% | 20000 |

The primary sample here has 48 quartets and five fits. Other rows vary one feature of the sample at a time. Equal-name weights use the original counts in every draw. The first 32 quartets exclude uploaders of the previous 40-group test. These checks are separate for each reader.

| Reader | Unit | Changed | Strongest observed early recipe | Fixed gain (pp) | Winning draws here | Here and higher |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio | Pair | 0% | 0% | −1.61 | 4003 | 4003 |
| Qwen2-Audio | Pair | 5% | 0% | +1.74 | 16026 | 16026 |
| Qwen2-Audio | Pair | 10% | 0% | +5.10 | 19885 | 19885 |
| Qwen2-Audio | Pair | 25% | 0% | +15.16 | 20000 | 20000 |
| Qwen2-Audio | Pair | 50% | 75% | +30.00 | 20000 | 20000 |
| Qwen2-Audio | Pair | 100% | 75% | +27.08 | 20000 | 20000 |
| Qwen2-Audio | Single | 0% | 0% | −0.94 | 3480 | 3480 |
| Qwen2-Audio | Single | 5% | 0% | +0.89 | 15889 | 15889 |
| Qwen2-Audio | Single | 10% | 0% | +2.73 | 19913 | 19913 |
| Qwen2-Audio | Single | 25% | 0% | +8.22 | 20000 | 20000 |
| Qwen2-Audio | Single | 50% | 75% | +16.14 | 20000 | 20000 |
| Qwen2-Audio | Single | 100% | 75% | +14.82 | 20000 | 20000 |
| MiDashengLM | Pair | 0% | 6.25% | +4.30 | 19661 | 19661 |
| MiDashengLM | Pair | 5% | 6.25% | +7.42 | 20000 | 20000 |
| MiDashengLM | Pair | 10% | 6.25% | +10.54 | 20000 | 20000 |
| MiDashengLM | Pair | 25% | 6.25% | +19.89 | 20000 | 20000 |
| MiDashengLM | Pair | 50% | 6.25% | +35.49 | 20000 | 20000 |
| MiDashengLM | Pair | 100% | 75% | +64.27 | 20000 | 20000 |
| MiDashengLM | Single | 0% | 6.25% | +2.01 | 19285 | 19285 |
| MiDashengLM | Single | 5% | 6.25% | +3.70 | 19999 | 19999 |
| MiDashengLM | Single | 10% | 6.25% | +5.40 | 20000 | 20000 |
| MiDashengLM | Single | 25% | 6.25% | +10.50 | 20000 | 20000 |
| MiDashengLM | Single | 50% | 6.25% | +19.00 | 20000 | 20000 |
| MiDashengLM | Single | 100% | 100% | +35.36 | 20000 | 20000 |

The strongest observed early recipe uses the test answers. It describes the upper envelope of the sample means. The two rightmost columns count draws that beat all seven recipes at the indicated rate or throughout the remaining range, respectively. The [record](evidence/mix/use.json) includes every integer rate. The original five-point retention rule still applies to the original endpoint alone.
