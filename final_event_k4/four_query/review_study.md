# What does changing the writing question recover?

[Design](review_protocol.md) · [Additional references](review_reference.md) · [Cue oracle](review_scope.md) · [Controlled lock](evidence/review/lock-controlled.json) · [Natural lock](evidence/review/lock-natural.json)

The [prespecified test](review_protocol.md) uses the two-epoch Cued selector on 40 fresh source quartets. It requires positive lower 95% limits in both readers, resampling quartets alone and then quartets and fits. Each endpoint must pass under both schemes. All intervals are pointwise.

| Test on 40 groups | Qwen2-Audio | MiDashengLM | Both schemes |
|---|---:|---:|---:|
| Change the cue, G | +34.93 [+29.70, +40.14] | +3.74 [+0.52, +6.80] | Met |
| Outside full grids, B + I | +28.88 [+23.55, +34.21] | +3.23 [+0.20, +6.07] | Met |
| Invariant contribution, I | +20.89 [+16.28, +25.70] | −0.13 [−2.60, +2.16] | Missed |

**Main claim, G and B + I together — Met.** **Stronger claim, G and I together — Missed.** A missed criterion means at least one lower limit fell short. The displayed intervals use both quartet and fit variation. Differences are in percentage points.

## What the earlier answers identify

Two earlier questions have opposite correct answers. With the target question and option order held fixed, success requires answering both recordings correctly. M uses the target as the writing cue and P averages the two earlier cues. G = M − P changes only the cue within a fit. The signed score 100S subtracts the percentage of fully inverted grids from that of fully following grids. A full grid covers two earlier and two target questions on one recording.

Assign E if either recording has a full grid. Assign I when the answer to this target is invariant to the two earlier cues on each recording. B contains the rest. Each contribution is wins minus losses divided by **all** trials, so E + B + I = G. An oracle may use the correct labels to pick a different earlier answer per recording. It cannot help in I. This is a bound on selecting from observed answers only.

With only M, P and S, the sharp lower bound for I in points is max(−P, M − 100), always nonpositive. This is why individual responses matter. The [exact enumeration](review_region.py) uses all 4,096 binary assignments and the nine vertices in Appendix B. Its explicit response mixtures also recover 9,929 feasible points exactly. The possible range below is algebraic. The other brackets describe sampling uncertainty.

| Cued | 100S | Possible I | Measured I | Current − oracle | Wins (%) | Losses (%) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio · 80 discovery | +5.33 | [−28.50, +51.39] | +16.20 | +5.01 [−0.07, +10.05] | 21.48 | 16.47 |
| MiDashengLM · 80 discovery | −0.20 | [−28.61, +19.41] | +1.82 | −3.40 [−5.78, −1.05] | 4.67 | 8.07 |
| Qwen2-Audio · 40 test | +3.83 | [−27.15, +53.89] | +20.89 | +12.68 [+5.63, +19.48] | 25.99 | 13.31 |
| MiDashengLM · 40 test | −0.29 | [−32.58, +20.03] | −0.13 | −5.76 [−9.11, −2.71] | 5.13 | 10.89 |

[Knocking or applause](evidence/review/witness.json) illustrates I. Under either earlier question about breathing or laughter, Qwen denies a knock on both recordings and MiDashengLM reports one on both (fit 17, yes in position A). With the knock question both models answer yes then no. We selected this example after inspecting the 80 discovery groups. The pattern of invariant failure and current success holds for 8/12 and 10/12 fit/order combinations.

## Expanding the original writer

| Relative to Matched on 40 groups | Change in M | Change in P | Change in 100S | Change in repeat rate |
|---|---:|---:|---:|---:|
| Qwen2-Audio · Matched+ | +7.47 [+1.80, +13.49] | −0.73 [−2.30, +0.90] | +4.01 [−3.46, +11.22] | −0.31 [−3.27, +2.25] |
| Qwen2-Audio · Matched★ | +8.59 [+3.67, +13.52] | −0.47 [−2.33, +1.42] | +6.77 [+1.25, +12.29] | +0.47 [−1.69, +2.92] |
| MiDashengLM · Matched+ | +7.40 [−1.59, +16.69] | +0.34 [−1.78, +2.27] | +7.34 [−9.40, +24.56] | +2.12 [−7.47, +12.70] |
| MiDashengLM · Matched★ | +11.33 [+5.21, +18.23] | +0.01 [−1.80, +1.52] | +12.92 [+2.45, +25.00] | +3.91 [−3.39, +12.44] |

Matched+ and Matched★ use the original writer architecture. The data, batch size and update count change together when moving from the 192-mixture fit. Each difference shares training seed indices. Repeat denotes agreement between the original prediction and the follow-up prediction.

## Changing the whole writer

Matched uses 192 mixtures. Matched+, Cued and Fixed receive the same 1,344 mixtures, 10,752 question exposures, 448 updates, batch size 24 and option-order rule. Fixed ignores the writing question. Each star denotes the writer's own best of eight development settings, including when this reuses the same weights. A fair exposure comparison need not cost equal time. See the [training ledger](evidence/review/budget.json).

| 40 groups | M (%) | P (%) | 100S | Repeat (%) | Fixed − M | Fixed − P | Fixed − M, independent fits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio · Matched | 61.90 | 6.85 | +60.44 | 96.09 | +5.26 [−0.39, +11.74] | +60.31 [+53.93, +66.55] | +5.26 [−0.55, +11.35] |
| Qwen2-Audio · Matched+ | 69.38 | 6.12 | +64.45 | 95.79 | −2.21 [−6.95, +2.19] | +61.04 [+54.57, +67.37] | −2.21 [−7.06, +2.29] |
| Qwen2-Audio · Matched★ | 70.49 | 6.38 | +67.21 | 96.56 | −3.33 [−8.20, +1.77] | +60.78 [+54.22, +67.23] | −3.33 [−8.10, +1.59] |
| Qwen2-Audio · Cued | 62.08 | 27.15 | +3.83 | 59.07 | +5.08 [+0.29, +10.16] | +40.01 [+33.52, +46.50] | +5.08 [−0.65, +11.15] |
| Qwen2-Audio · Cued★ | 64.06 | 25.51 | +5.13 | 59.20 | +3.10 [−1.02, +7.24] | +41.65 [+35.14, +48.14] | +3.10 [−1.61, +7.94] |
| Qwen2-Audio · Fixed | 67.16 | 67.16 | 0.00 | 49.24 | — | — | — |
| MiDashengLM · Matched | 56.17 | 5.87 | +48.72 | 90.83 | +12.55 [+6.07, +20.10] | +62.85 [+56.81, +68.85] | +12.55 [+5.94, +20.16] |
| MiDashengLM · Matched+ | 63.57 | 6.21 | +56.07 | 92.95 | +5.16 [+0.03, +10.68] | +62.51 [+56.68, +68.39] | +5.16 [−0.23, +10.86] |
| MiDashengLM · Matched★ | 67.50 | 5.89 | +61.64 | 94.74 | +1.22 [−2.97, +5.21] | +62.84 [+56.95, +68.78] | +1.22 [−3.05, +5.26] |
| MiDashengLM · Cued | 67.42 | 63.68 | −0.29 | 50.01 | +1.30 [−2.76, +5.21] | +5.04 [+1.54, +8.48] | +1.30 [−2.79, +5.42] |
| MiDashengLM · Cued★ | 67.42 | 63.68 | −0.29 | 50.01 | +1.30 [−2.76, +5.21] | +5.04 [+1.54, +8.48] | +1.30 [−2.79, +5.42] |
| MiDashengLM · Fixed | 68.72 | 68.72 | 0.00 | 50.31 | — | — | — |

Repeat compares the first prediction and the follow-up under the same answer order. Relative to each writer require a strictly positive lower limit for the P change, a lower limit of at least −5 pp for the M change, and a lower limit above 50% for Fixed's individual accuracy, on both readers. The second scheme shares seed indices across methods. The third scheme resamples the two families independently.

Reversing only the order of the first question gives 94.47% and 92.23% agreement with the model's own earlier prediction for Matched+ on Qwen and MiDashengLM.

| Reference | Quartets only | Quartets and paired fits | Joint decision | Independent fits |
|---|---:|---:|---:|---:|
| Matched | Met | Met | Met | Met |
| Matched+ | Missed | Missed | Missed | Missed |
| Matched★ | Missed | Missed | Missed | Missed |
| Cued | Met | Met | Met | Met |
| Cued★ | Met | Met | Met | Met |

Source quartets each contain four mixtures. The 160 new parents and their uploaders are unique within the sample. The 18 event names are familiar. Earlier inventories outside the specified exclusions include other files from 141 of these uploaders. The test supports a claim about new sources with this design.

## Which part of the gain repeats?

| Cued · 40 groups | Total | Outside full grids | Invariant | Remaining B |
|---|---:|---:|---:|---:|
| Qwen2-Audio · All six | +34.93 [+29.70, +40.14] | +28.88 [+23.55, +34.21] | +20.89 [+16.28, +25.70] | +7.99 [+5.49, +10.61] |
| Qwen2-Audio · Omit seed 17 | +34.03 [+28.80, +39.27] | +27.75 [+22.38, +33.03] | +20.31 [+15.63, +25.19] | +7.44 [+4.98, +10.14] |
| MiDashengLM · All six | +3.74 [+0.52, +6.80] | +3.23 [+0.20, +6.07] | −0.13 [−2.60, +2.16] | +3.36 [+1.82, +4.93] |
| MiDashengLM · Omit seed 17 | +3.61 [+0.05, +6.94] | +3.13 [−0.23, +6.16] | −0.25 [−3.00, +2.19] | +3.38 [+1.69, +5.08] |

The prespecified six-fit test passes outside full grids. On MiDashengLM the lower limit is close to zero and crosses it when we omit the development fit. Invariant replies can accompany either gains or losses. Below the two columns of wins and losses use all trials as the denominator.

| All six | Invariant (%) | Wins in I (%) | Losses in I (%) | Net in I (pp) |
|---|---:|---:|---:|---:|
| Qwen2-Audio | 57.32 | 23.05 | 2.16 | +20.89 [+16.28, +25.70] |
| MiDashengLM | 80.08 | 5.00 | 5.13 | −0.13 [−2.60, +2.16] |

| Qwen minus MiDashengLM | Difference (pp) | Groups | Groups and aligned fits | Groups and independent fits |
|---|---:|---:|---:|---:|
| Total | +31.20 | [+26.42, +36.00] | [+25.14, +37.16] | [+25.33, +37.04] |
| Outside full grids | +25.65 | [+21.28, +30.05] | [+19.38, +31.81] | [+19.78, +31.45] |
| Invariant | +21.02 | [+16.85, +25.34] | [+15.78, +26.25] | [+15.94, +26.07] |
| Remaining B | +4.64 | [+2.81, +6.46] | [+2.03, +7.43] | [+1.94, +7.45] |
| Current minus oracle | +18.44 | [+13.57, +23.49] | [+10.65, +25.81] | [+10.94, +25.60] |

These direct differences between the two readers were added after seeing both sets of responses. Each draw keeps the same source quartets in both readers. We report paired and independent sampling of training fits. The contrasts describe these two systems and use pointwise intervals. They cannot isolate the cause of a difference.

## How often would a later question concern the other sound?

This interpretation was added after seeing Qwen's 40-group results. It keeps every endpoint and the five-point rule above. Consider a hypothetical mixture of the same paired trials. With probability x, a request concerns the other slot. Otherwise the writing question repeats. Keep the distribution within each type fixed. If F is Fixed's paired accuracy, its expected difference from an early writer is **F − M + x(M − P)**. The cue gain G is the slope. This identity assigns no monetary or latency costs.

| 40 groups | Intersection (%) | Quartets | Quartets and aligned fits | Quartets and independent fits |
|---|---:|---:|---:|---:|
| Qwen2-Audio · Matched+ | +3.50 | [−2.01, +8.89] | [−3.62, +10.63] | [−3.83, +10.78] |
| Qwen2-Audio · Matched★ | +5.20 | [−1.10, +11.39] | [−2.90, +12.57] | [−2.59, +12.48] |
| MiDashengLM · Matched+ | −8.99 | [−15.31, −2.50] | [−20.40, −0.04] | [−20.62, +0.38] |
| MiDashengLM · Matched★ | −1.99 | [−7.26, +3.38] | [−8.84, +4.72] | [−8.85, +4.81] |

The signed intersection is 100(M − F)/(M − P). A negative value puts the crossing below the possible range, so Fixed has the higher sample mean even at zero changes. In these comparisons G stays positive in every bootstrap draw. We recompute the intersection inside each draw, preserving the common recordings and the dependence between M and P. The intervals are descriptive. They give no guarantee for real dialogue and cannot replace a separate check of original accuracy.

## Natural recordings and independent training runs

Here success means answering two opposite-label human questions about **one recording**. The older studies used 472 adaptation files, 80 development files and 100 balanced internal test files from the public train and validation splits. The primary teacher-only method failed the joint test. Lab, a separate control with 1,888 extra human labels, passed the five original criteria in the [original analysis](natural_study.md).

The first six fits used the same seed numbers in two different architectures. Below, all three columns concern the same Lab minus original-question Matched difference on the same 100 files. The complete bootstrap distribution integrates over training indices and 50 exchange pairs by polynomial convolution. Enumerating all 720 fit alignments measures sensitivity to pairing, with no probability interpretation for success.

| Original six | Original 20k draws | Paired, full law | Independent, full law | Range of paired lower limits | Meet −5 |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | +0.63 [−4.58, +5.77] | [−4.625, +5.771] | [−5.104, +6.417] | [−5.854, −4.313] | 296/720 |
| MiDashengLM | +25.00 [+17.17, +33.38] | [+17.083, +33.333] | [+17.479, +33.167] | [+16.771, +18.292] | 720/720 |

For six draws there are 462 possible fit-count vectors. Give each its multinomial mass. Conditional on counts on the two sides, histogram the 50 possible single-exchange differences. Convolve this histogram with itself to obtain the sum over 50 draws. Mix over counts using either the specified alignment or independent multinomial weights. The [implementation](review_exact.py) uses floating-point FFTs and the inverse discrete CDF at 2.5% and 97.5%. These are properties of the empirical resampling law. They do not guarantee exact population coverage.

The replication uses **ten new fits per family** with no seed alignment across families. Each Lab model shares an index with its own Wide parent. All methods share the same resampled recording exchanges. The 16-fit summary adds the original six. The 20 other recordings are disjoint, with three questions of one sign and one of the other. Their ten swaps are analyzed separately. Only one additional balanced file was available.

| Reader · files · fits | Lab (%) | Lab − M | Lab − P | Lab − Wide | Lab − Raw |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio · 100 files · 10 | 60.14 | +0.59 [−13.84, +10.69] | +46.10 [+32.11, +55.91] | +4.93 [+1.14, +9.00] | −2.24 [−16.24, +6.94] |
| MiDashengLM · 100 files · 10 | 75.11 | +25.16 [+17.08, +33.36] | +49.89 [+42.73, +56.51] | +2.03 [−1.98, +6.31] | −5.89 [−10.04, −1.99] |
| Qwen2-Audio · 100 files · 16 | 62.16 | +0.60 [−9.20, +8.01] | +48.53 [+38.96, +55.91] | +5.05 [+1.45, +8.74] | −0.22 [−9.65, +6.42] |
| MiDashengLM · 100 files · 16 | 75.47 | +25.10 [+18.33, +32.03] | +51.13 [+44.60, +57.23] | +2.32 [−1.50, +6.40] | −5.53 [−9.47, −1.80] |
| Qwen2-Audio · 20 files · 10 | 37.83 | +1.00 [−11.42, +12.92] | +27.08 [+12.21, +42.21] | +7.17 [+0.50, +13.67] | +7.83 [−8.50, +23.50] |
| MiDashengLM · 20 files · 10 | 50.08 | +14.92 [+2.58, +27.58] | +26.92 [+14.58, +39.96] | +5.00 [−2.92, +12.67] | −8.25 [−17.08, −0.58] |

Test the original three criteria against Matched plus strictly positive lower limits against text alone and exchanged recordings. Check improvement over Wide and retention within five points of Raw separately. Require both readers and both resampling schemes, keeping whole swaps together throughout.

| Recordings · fits | Five task criteria | Gain over Wide | Retain vs Raw |
|---|---:|---:|---:|
| 100 files · 10 | Missed | Missed | Missed |
| 100 files · 16 | Missed | Missed | Missed |
| 20 files · 10 | Missed | Missed | Missed |

Here are the five lower endpoints in the fresh replication. Require Lab minus M at least −5 pp, each other difference positive, and single accuracy above 50%. We keep all runs and the same 192-mixture Matched reference on both sets. Swaps and fits are sampled independently of each other.

| Ten new fits | Resample | Lab − M | Lab − P | Lab − text | Lab − swap | Single (%) | Five criteria |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio · 100 files | Swaps | −2.85 | +42.29 | +35.55 | +24.00 | 76.06 | Met |
| Qwen2-Audio · 100 files | Swaps and fits | −13.84 | +32.11 | +26.23 | +20.96 | 71.29 | Missed |
| MiDashengLM · 100 files | Swaps | +19.60 | +44.37 | +29.43 | +29.53 | 83.74 | Met |
| MiDashengLM · 100 files | Swaps and fits | +17.08 | +42.73 | +29.28 | +29.20 | 83.56 | Met |
| Qwen2-Audio · 20 files | Swaps | −6.58 | +14.79 | +19.42 | +8.92 | 55.00 | Missed |
| Qwen2-Audio · 20 files | Swaps and fits | −11.42 | +12.21 | +16.58 | +7.25 | 54.44 | Missed |
| MiDashengLM · 20 files | Swaps | +3.75 | +15.75 | −2.08 | +8.17 | 63.50 | Missed |
| MiDashengLM · 20 files | Swaps and fits | +2.58 | +14.58 | −2.50 | +7.75 | 63.19 | Missed |

Only MiDashengLM passes the task criteria on 100 recordings. The strong follow-up score on Qwen coexists with substantial uncertainty about original-question retention. On the additional 20 recordings, Qwen misses retention and MiDashengLM has no clear advantage over text alone.

| Lab − M, ten fits | Files | Pairs | Difference (pp) | −3 | −5 | −10 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio · Standard | 100 | 400 | +0.59 [−13.84, +10.69] | Missed | Missed | Missed |
| Qwen2-Audio · Both option orders | 100 | 400 | +4.15 [−9.93, +14.58] | Missed | Missed | Met |
| Qwen2-Audio · No repeated stems | 88 | 251 | +0.96 [−13.44, +11.57] | Missed | Missed | Missed |
| Qwen2-Audio · Strict uploaders | 48 | 192 | +1.59 [−13.62, +13.59] | Missed | Missed | Missed |
| Qwen2-Audio · Unanimous labels | 43 | 103 | +0.39 [−17.66, +14.33] | Missed | Missed | Missed |
| MiDashengLM · Standard | 100 | 400 | +25.16 [+17.08, +33.36] | Met | Met | Met |
| MiDashengLM · Both option orders | 100 | 400 | +27.68 [+18.75, +36.78] | Met | Met | Met |
| MiDashengLM · No repeated stems | 88 | 251 | +22.17 [+13.08, +31.12] | Met | Met | Met |
| MiDashengLM · Strict uploaders | 48 | 192 | +29.87 [+18.44, +41.09] | Met | Met | Met |
| MiDashengLM · Unanimous labels | 43 | 103 | +39.32 [+27.89, +50.57] | Met | Met | Met |

The prespecified tolerance is −5 pp. Other tolerances and scoring rules are sensitivity analyses. No repeated stems excludes literal support or development stems from the scored pair. Unanimous means all three votes agree on each question. These two restrictions weight eligible pairs equally. The strict uploader check uses intact swaps involving 48 recordings.

| Ten fits | Recording-only interval | Simulation bracket for lower limit | Omit one Lab | Omit one Matched |
|---|---:|---:|---:|---:|
| Qwen2-Audio | [−2.85, +4.09] | [−13.975, −13.650] | [−0.44, +6.87] | [−0.70, +1.11] |
| MiDashengLM | [+19.60, +30.68] | [+16.988, +17.163] | [+24.81, +25.61] | [+24.02, +26.83] |

The 99% binomial rank bracket quantifies simulation error in the estimated 2.5th percentile. The last two columns give the range of **mean differences** after dropping any one fit on the named side. More fits add no independent recordings.

The Qwen parent for seed 2015 reached 48.64% single accuracy in its second training epoch and 4.30% on development pairs. Its Wide and Lab descendants achieved 3.875% and 3.625% paired accuracy on the 100 files. The other nine Lab fits scored 63.25% to 69.375%. This observation motivated the [separate Qwen training plan](stability.md). It does not change eligibility in this replication.

The extra 20 files all come from validation. Their uploaders are distinct from those in all three Clotho sets, although three have other files in wider historical inventories. Of 80 prompts, 17 also occur in adaptation or development and one more occurs in the 100. On 49 questions the vote is split 2–1. There are 54 positive labels. An always-yes reader would get 67.5% of single questions right but no opposite-label pairs. Balanced single accuracy weights the two classes equally within each recording. The original five-criterion decision keeps its original single-question rule.

| 20 files · Lab | Single (%) | Balanced (%) | Paired (%) | Paired gain over text | Paired gain over swap |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | 61.63 | 65.25 | 37.83 | +29.50 [+16.58, +42.50] | +18.00 [+7.25, +30.00] |
| MiDashengLM | 69.31 | 72.46 | 50.08 | +14.25 [−2.50, +31.25] | +25.25 [+7.75, +42.75] |

## How much does the natural reference matter?

| 100 files | M (%) | P (%) | Cue gain | I contribution | Current − oracle | Lab − M |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio · Original six | 64.90 | 12.95 | +51.95 [+44.36, +59.71] | +13.65 [+10.79, +16.71] | +0.85 [−2.50, +4.50] | +0.63 [−5.13, +6.42] |
| Qwen2-Audio · New ten | 59.55 | 14.04 | +45.51 [+39.76, +51.14] | +12.85 [+10.33, +15.49] | −1.51 [−4.36, +1.36] | +0.59 [−13.84, +10.69] |
| Qwen2-Audio · Matched+ | 55.90 | 15.28 | +40.61 [+34.15, +47.69] | +13.02 [+10.06, +16.08] | −0.15 [−3.50, +3.29] | +4.24 [−10.74, +15.40] |
| Qwen2-Audio · Matched★ | 49.19 | 12.41 | +36.78 [+25.61, +47.46] | +14.58 [+11.52, +18.06] | +0.58 [−2.65, +4.02] | +10.95 [−6.39, +26.40] |
| MiDashengLM · Original six | 51.06 | 22.88 | +28.19 [+17.04, +39.02] | +7.69 [+5.13, +10.58] | −2.90 [−5.85, +0.10] | +25.00 [+17.46, +33.15] |
| MiDashengLM · New ten | 49.95 | 25.22 | +24.73 [+15.29, +34.58] | +6.80 [+4.46, +9.26] | −1.51 [−4.10, +1.19] | +25.16 [+17.08, +33.36] |
| MiDashengLM · Matched+ | 55.33 | 23.73 | +31.60 [+23.98, +39.05] | +6.90 [+4.63, +9.48] | −3.50 [−6.65, −0.33] | +19.78 [+12.92, +26.93] |
| MiDashengLM · Matched★ | 64.35 | 19.98 | +44.38 [+39.46, +49.68] | +8.00 [+5.40, +10.81] | −3.13 [−6.69, +0.44] | +10.76 [+5.52, +15.76] |

Use one grid per positive-negative pair and layout here. Both target answers must remain unchanged under the two other questions to count as I. Each cue comparison shares fit indices. For the last column use independent fits, ten Lab fits against each expanded six-fit Matched reference and the corresponding Lab fits for each original reference. No expanded reference replaces a prespecified decision. The controlled sharp region is specific to changing one source across two files. The unbalanced set has no opposite-label earlier cues for this diagnostic.

## Does changing retrieval hardware affect the conclusion?

We added [this check](review_device.py) after the scheduler assigned a Blackwell GPU to Qwen during the replication. The original six-fit study used an RTX A6000 for retrieval. For the new ten fits we read the same serialized inputs on an A6000, leaving all labels, fit indices, prompt batches, reader weights and uncertainty calculations fixed. This isolates retrieval. We never refit, re-encode or change the registered decision. The test covers the 100 balanced recordings only.

| Reader | Primary GPU | Changed Matched | Wide | Lab | Exchanged Lab |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | PRO 5000 Blackwell | 116/32000 | 39/8000 | 59/8000 | 54/8000 |
| MiDashengLM | PRO 5000 Blackwell | 309/32000 | 33/8000 | 27/8000 | 44/8000 |

Counts compare native A/B decisions. Matched includes all 16 pairs of written and read questions, including pairs outside the scored subset. The following differences use the actual paired task. Text and Raw scores are held fixed in the comparison.

Qwen2-Audio changes 268 of 56,000 (0.48%). MiDashengLM changes 413 of 56,000 (0.74%). All threshold decisions stay the same under both resampling schemes.

| 100 files · ten fits | Lab − M | Lab − P | Lab − Wide | Lab − Raw | Five criteria |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio · Primary | +0.59 [−13.84, +10.69] | +46.10 [+32.11, +55.91] | +4.93 [+1.14, +9.00] | −2.24 [−16.24, +6.94] | Missed |
| Qwen2-Audio · Replay | +0.69 [−13.65, +10.84] | +46.02 [+32.10, +55.83] | +5.10 [+1.38, +9.09] | −2.24 [−16.11, +6.94] | Missed |
| MiDashengLM · Primary | +25.16 [+17.08, +33.36] | +49.89 [+42.73, +56.51] | +2.03 [−1.98, +6.31] | −5.89 [−10.04, −1.99] | Met |
| MiDashengLM · Replay | +25.06 [+17.00, +33.25] | +49.98 [+42.74, +56.68] | +2.05 [−2.06, +6.40] | −5.83 [−10.01, −1.91] | Met |

## Replay

Run from the project root after restoring the [score archive](README.md). All commands below use CPU only.

~~~sh
q=final_event_k4/four_query
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in review_budget review_cues review_human review_scope review_device review_exact
do
  taskset -c 0-3 python3 -B "$q/$stage.py" complete || exit 1
done
for stage in review_cue_test review_region review_human_test
do
  taskset -c 0-3 python3 -B "$q/$stage.py" --complete || exit 1
done
taskset -c 0-3 python3 -B "$q/review_witness.py"
taskset -c 0-3 python3 -B "$q/review_report.py" check
~~~

[Controlled estimates](evidence/review/controlled.json) · [Natural estimates](evidence/review/human.json) · [Cue changes on human questions](evidence/review/natural_cues.json)
