# One first-answer coordinate and an acoustic record for unknown follow-ups

The stored object is four BF16 vectors at each frozen model's width. Entry zero is the ESC-trained writer's signed first-answer coordinate. The other entries carry 64 chronological sets of acoustic coefficients. A shared principal-component basis was fitted to 3,072 frames sampled from the 192 writer-training ESC recordings without using their questions or labels. The first question remains available as dialogue text. An exact repeat reads the sign of entry zero. For a new question the native reader receives the 64 reconstructed projected embeddings. Archive readers run in separate processes after writing, with no waveform reads. This changes the interface and increases reader positions relative to the ordinary four-position writer.

| Backbone | BF16 archive per recording | PCA rank per frame | Shared acoustic basis and center |
| --- | ---: | ---: | ---: |
| Qwen2-Audio | 32 KiB | 255 | 4 MiB |
| MiDashengLM | 28 KiB | 223 | 3.0625 MiB |

The basis cost is shared across seeds and recordings. These byte counts exclude the common frozen model, writer and optional first-question text, file indexing, serialization headers and the existing seed-specific train-fitted answer direction. The latter needs 4D FP32 values and a scalar at write time. The packed reader uses 64 positions for a new question; wall-clock speed and compute parity were not endpoints.

## Scorecard

Each cohort contributed 48 full-audio development-gate clips and 144 held-out test clips. Fresh recordings and uploaders were selected before scoring and excluded those used by both prior FSD experiments. The fresh cohort contains five test follow-up stems and is concentrated in speech and chatter. The breadth cohort is the original FSD test set and covers 23 stems. These were known recordings under earlier methods; the breadth check used the identical fitted basis with no tuning. Each result averages both layouts and writer seeds 17, 23, 41 over the same 36 quartets.

| Cohort and model | Matched, writer → packed | Follow-up, writer → packed | Paired follow-up gain in points [95% quartet interval] | Full-audio follow-up |
| --- | ---: | ---: | ---: | ---: |
| Fresh, Qwen2-Audio | 85.8 → 86.6 | 50.2 → 59.7 | +9.5 [2.5, 16.6] | 71.9 |
| Fresh, MiDashengLM | 84.8 → 88.7 | 54.5 → 71.5 | +17.0 [10.6, 23.1] | 84.4 |
| Breadth, Qwen2-Audio | 79.4 → 80.6 | 45.4 → 53.1 | +7.8 [2.3, 13.4] | 73.3 |
| Breadth, MiDashengLM | 79.3 → 83.8 | 48.3 → 80.9 | +32.6 [24.5, 40.6] | 86.8 |

All four conditions cleared the positive follow-up gain, above-chance absolute performance and matched −5-point noninferiority requirements. Qwen's absolute breadth result was 53.1% [50.7, 55.9]. Giving each event equal weight reduced Qwen's fresh-cohort gain to +4.2 points. Full per-event counts and the unrounded seed and quartet estimates are provided beside each cohort's raw results. The conclusions are conditional on these models, the fixed writer seeds and these binary questions. The source labels can omit audible events.

## Controls

- Swapping only the acoustic component with a same-first-truth, opposite-follow-up-truth recording reduced follow-up accuracy by 19.4 and 43.1 points for fresh Qwen and MiDashengLM, and 6.2 and 61.8 on the breadth set. The matched decisions were identical to the original archive for every swap. The paired control also changes other acoustic properties of the recording.
- Reading full-width 64-bin temporal means before PCA gave Qwen follow-up accuracy of 60.8% fresh and 54.5% on breadth, against 59.7% and 53.1% after packing. MiDashengLM dropped from 82.6% to 71.5% and from 86.5% to 80.9%. Compression and temporal averaging still lose information. The earlier fixed-repetition study tested an increase in reader positions with no additional temporal measurements.
- The prespecified alternative stores the full-audio reader's matched answer in the same acoustic record. It produced identical follow-up decisions. A post-hoc stronger alternative caches the original *trained writer's* native matched decision (mean semantic margin across its two option layouts) instead. The axis sign's matched advantage over this cache on fresh data was +0.9 points [−1.2, 3.2] for Qwen and +3.5 [1.2, 6.0] for MiDashengLM. A direct answer cache is a competitive choice. The acoustic payload accounts for the follow-up improvement.
- The original coordinate transplant established a causal effect on binary reader decisions. Here the routed matched branch explicitly reads the sign. This use of the coordinate is mechanistically informed engineering; success of the archive alone is not new causal evidence. Routing a paraphrase or a negated original question has not been established in these two experiments.

## Reproduction

From the repository root use the project's study Python and the existing single-GPU launcher. Prepare the fresh manifest with final_event_k4/split_store/prepare_fresh.py. Run final_event_k4/split_store/run.sh with one idle physical GPU number and then run it with the same GPU number and the additional argument broad. The entry points preserve completed stages and the final CPU audit validates all required hashes. The cohort manifests, gates, codebooks, actual packed records, full-answer-cache records, raw logits, baseline outputs, seed tables and paired intervals are included. Original waveform retrieval follows the pinned FSD50K metadata and SHA-256 checks in confirm/prepare.py.

Run report_store.py and cache_control.py with the project Python for the CPU checks and statistics. Set EVENT_STORE_COHORT=broad for the breadth outputs. The audit checks all expected clip, truth, prompt-layout and seed combinations, exact BF16 record sizes, zero padding, score and archive fingerprints, identical acoustic coefficients across seeds and cached controls, and the identity of both donors' follow-up logits and recipients' original logits. All results are conditional on the fixed first-question routing rule.

## Using an individual record

The archive launcher can write one record from a waveform and reuse it from a separate process with arbitrary event questions. From the repository root, replace the GPU number with one idle physical card. The first command refuses to overwrite an existing archive. Use the same model and writer seed for reading.

    final_event_k4/repair/launch.sh 5 qwen 17 archive write final_event_k4/cache/confirm/audio/425436.wav 'Can you hear someone coughing?' final_event_k4/tmp/example.pt
    final_event_k4/repair/launch.sh 5 qwen 17 archive ask final_event_k4/tmp/example.pt 'Can you hear someone coughing?' 'Can you hear someone speaking?'

The reader consumes the shared model and basis, the archive and the new question. The archive carries the first question and shared model identifiers alongside the measured BF16 tensor. It contains no waveform, clip path or event labels. The tool returns answers and signed yes margins under each layout. The reported experiment scores the two layouts separately, whereas the example interface also returns an answer based on their mean margin.
