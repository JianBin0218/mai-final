# A byte-matched conventional audio baseline

Both archive types store the same first-answer scalar. The fixed feature archive stores 64 sets of projected acoustic coefficients. The alternative uses its entire remaining allowance for a self-contained Ogg Opus stream of the recording. All 576 model/clip combinations fit, including the two-byte scalar and Ogg headers, without discarding any recording time. Both branches use the same native reader, prompts and two answer layouts after reconstruction. Audio decoding and the original acoustic encoder are required for the first waveform follow-up. The acoustic branch and clip allocation do not depend on writer seed, so each clip was measured once per model.

| Cohort, model | Feature archive | Opus | Full audio | Opus advantage [95% quartet interval] | First follow-up ms, feature / Opus |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh, Qwen2-Audio | 59.7% | 69.8% | 71.9% | +10.1 [5.6, 14.6] | 31.0 / 123.5 |
| Breadth, Qwen2-Audio | 53.1% | 72.9% | 73.3% | +19.8 [15.3, 24.7] | 31.8 / 124.8 |
| Fresh, MiDashengLM | 71.5% | 82.6% | 84.4% | +11.1 [5.9, 16.7] | 31.4 / 86.4 |
| Breadth, MiDashengLM | 80.9% | 84.4% | 86.8% | +3.5 [−2.1, 9.0] | 32.0 / 85.2 |

Times are medians for one paired-layout follow-up on a single RTX 6000 Ada with both compressed archives in host memory, warm model and text template caches, synchronized GPU timing and alternating execution order. Retaining the projected Opus features for later questions brought the median reader times to 71.4–73.3 ms on Qwen and 32.9–33.6 ms on MiDashengLM, at a larger resident feature size. The latency comparison applies to this implementation and machine. These data establish an accuracy versus first-read cost tradeoff; the data do not support a best-accuracy-at-fixed-bytes claim for the tested feature archive.

Run prepare_codec.py with the study Python, then run wave_cache/run.sh with one idle GPU. Run analyze_wave.py on CPU to verify the stream budgets, durations, exact packed baseline logits, score hashes, and decoded PCM hashes, and regenerate the summary. Stream blobs reside locally and are excluded from Git. Rebuilding with the same library versions can generate a new Ogg stream serial. Only a full-duration reconstruction with the same recorded length, header, byte budget and decoded PCM digest is accepted. The saved stream manifests, parameters and source archives are sufficient to rebuild each stream from its pinned source recording.
