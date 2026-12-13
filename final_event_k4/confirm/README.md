# Generalization to unseen event questions on natural FSD50K recordings

Selection and endpoints were fixed in protocol.txt before predictions. The manifest contains 192 distinct Freesound clips from 192 uploaders, with 12 development and 36 held-out test quartets. Each quartet has one first-event stem and one follow-up stem, with all four joint label combinations represented. Both models qualified on the 48 development clips. Full-audio vs text-only follow-up accuracy was 87.5% vs 50.0% for MiDashengLM and 68.8% vs 50.0% for Qwen2-Audio.

| Frozen model and memory | Original question (%) | Unseen follow-up (%) |
| --- | ---: | ---: |
| MiDashengLM, full audio | 84.0 | 86.8 |
| MiDashengLM, 4 writer vectors | 79.3 | 48.3 |
| MiDashengLM, 4 temporal means | 76.0 | 76.0 |
| MiDashengLM, arithmetic mixture of writer and means | 74.9 | 54.7 |
| Qwen2-Audio, full audio | 69.4 | 73.3 |
| Qwen2-Audio, 4 writer vectors | 79.4 | 45.4 |
| Qwen2-Audio, 4 temporal means | 50.3 | 49.7 |
| Qwen2-Audio, arithmetic mixture of writer and means | 77.7 | 47.0 |

Both questions use the same memory and the frozen model's own reader. Pooling uses projected audio and requires no class-specific supervision. Three writer seeds and both answer layouts are averaged within the 36 held-out source quartets. The full-audio and pooling rows each use one deterministic run. The paired 95% quartet bootstrap interval for the pooling advantage on follow-ups is +19.0 to +36.8 percentage points for MiDashengLM and −0.5 to +9.1 for Qwen. An exploratory paired interaction comparing the advantages between the two specific checkpoints was +23.5 points [+15.2, +32.2]. The arithmetic mixture failed the prespecified criterion for improving over both pure memories on equally weighted questions for either model.

The following commands run from the repository root in the existing study environment. Restore study source audio and frozen writer checkpoints first. Run confirm/prepare.py using the study Python to reconstruct the pinned selection and fetch verified waveforms. Run final_event_k4/confirm/run.sh with one idle physical GPU number to execute both development gates and eligible tests serially. Run final_event_k4/confirm/stats.py using the study Python to reproduce the audit, tables and quartet intervals from the saved logits and writer checkpoints on CPU. The per-seed JSON files bind the protocol, manifest, weights and raw score tables by SHA-256.

The held-out recordings are disjoint from known project training and prior evaluation IDs. Foundation-model pretraining membership is unknown. FSD50K negatives are unannotated events and can include audible but unlabeled sounds. All estimates concern binary event questions in this balanced test design. The model interaction combines multiple differences between pretrained checkpoints and cannot isolate an architectural cause.
