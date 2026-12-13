# Does removing the original answer restore follow-up accuracy?

Each model and seed reused its one-dimensional ESC-trained answer direction and training midpoint. A fixed edit returned the memory to that midpoint, using only the original four-vector memory. The norm-matched sham used the same signed displacement along an orthogonal direction. Each native reader received the same stored tensor for the original and follow-up questions. This follow-on reused the previously analyzed 36 FSD50K test quartets. The rules in protocol.txt were committed before scoring these edits.

| Model | Second answer agrees with first question's truth, unchanged → centered | Second question correct, unchanged → centered | Paired accuracy gain in points [95% interval] | Original question correct, unchanged → centered |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-Audio | 79.3% → 51.7% | 45.5% → 50.1% | +4.6 [−1.3, 10.4] | 79.4% → 53.4% |
| MiDashengLM | 78.7% → 54.6% | 48.1% → 50.9% | +2.8 [−2.5, 7.9] | 79.5% → 53.4% |

The intervention reduced the native reader's dependence on the original answer. Both centered follow-up intervals include chance and neither improvement over the norm-matched sham was conclusive. Original-question performance declined by about 26 percentage points in each model. Both prespecified recovery and practical-repair criteria failed.

Use run.sh with one idle GPU, from the existing study checkout, for all six sequential evaluations. The independent source checks, saved per-seed score fingerprints, references to fitted axes and exact original memory tensor hashes are verified by analyze.py. Means and bootstrap intervals in summary.json average the two answer layouts and three fixed writer seeds within recording quartets. Baselines here were rescored in the same inference batch as the controls. Original memories match the initial replication by tensor hash; rounded native accuracies can differ slightly between scoring batches.
