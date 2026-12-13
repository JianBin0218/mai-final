# Fixed storage at the acoustic encoder's native time resolution

The first-answer scalar and ESC-fitted basis are fixed. Both archives retain exactly 4D BF16 numbers including a two-entry source-length field. One stores 64 temporal averages, allocating most entries to PCA dimensions. The other stores every projected frame and uses fewer dimensions when the clip is longer. The reader scores both option layouts after decoding the saved record, with no raw audio. The read-length cohort is a held-out representation test: prior pooling scores were available, but neither PCA method had been run there. FSD breadth is a secondary cohort with known fixed64 and waveform results.

| Cohort, model | Fixed 64 | Stretch 64 stored bins to native length | Store and read native grid | Paired native minus fixed [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Held, Qwen2-Audio | 56.2% | 61.1% | 64.2% | +8.0 [2.8, 13.2] |
| Breadth, Qwen2-Audio | 53.1% | 60.1% | 62.2% | +9.0 [3.8, 14.2] |
| Held, MiDashengLM | 84.0% | 84.0% | 85.4% | +1.4 [−1.0, 3.8] |
| Breadth, MiDashengLM | 80.9% | 79.9% | 79.9% | −1.0 [−4.9, 2.8] |

Qwen passed the primary accuracy endpoint in both cohorts. Its gain over stretching the same 64 stored bins had intervals crossing zero on both, so the experiment cannot uniquely attribute the gain to retaining more independent acoustic measurements. Reading the native record at 64 positions reduced Qwen to 55.9% on held and 53.5% on breadth. This favors a role for how many positions the reader receives for that clip. MiDashengLM had 64.5 median native positions in the held cohort, versus Qwen's 324, and had no conclusive gain. Qwen held medians were 29.9 ms for fixed64 and 72.2 ms for native-grid readout. The broader Qwen result remained 10.8 points below the byte-matched Opus baseline [5.6, 16.7 points below]. Both layouts share one acoustic payload, independent of writer seed. Nothing about the first answer or the text router changes.

The CPU audit rechecks header equality, stored and exposed lengths, padding, effective ranks, budgets, complete clips and original fixed logits. Run native_rate/run.sh with one idle GPU, or analyze_rate.py with the study Python to reproduce the intervals and timing medians from saved first-read measurements. Latency includes record transfer, reconstruction, the native decoder and both A/B layouts on one RTX 6000 Ada. The full encoder and writer are excluded from read timing.
