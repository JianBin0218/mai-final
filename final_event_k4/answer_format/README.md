# Does the first-answer coordinate transfer to unrestricted generation?

FSD50K development and test sets were already used for the A/B experiment. All new generations use the full vocabulary, greedy decoding and the native frozen language head. Both backbones passed both new full-audio development gates. On 48 development clips full-audio direct follow-up accuracy was 64.6% (Qwen) and 87.5% (MiDashengLM); in label-free naming, unseen-target balanced mention accuracy was 77.1% and 75.0%. Raw strings, token IDs, stopping status, and memory fingerprints are in the per-seed JSONL files.

On the 144 test clips, the table shows transplant minus equal-norm sham in percentage points with paired 95% quartet intervals. Direct QA measures agreement of the **second** answer with the donor's first-event truth. Naming measures whether a caption's **first-event mention** agrees with that donor truth. These are different outcomes, so we do not subtract their effect sizes. Test cases, latents, donor assignments and both edits match the prior A/B study by tensor hash.

| Model | Direct yes/no | Name sounds with no choices or event cues |
| --- | ---: | ---: |
| Qwen2-Audio | +59.5 [49.1, 69.2] | +2.1 [−1.2, 5.3] |
| MiDashengLM | +53.5 [42.8, 63.7] | +2.5 [0.0, 5.3] |

Both direct effects also pass the comparison to unchanged latents. All direct responses parsed. Neither naming effect passes the prespecified requirement of strictly positive lower bounds against both controls. Integer bootstrap counts preserve exactly zero at the decision boundary. The weak naming result has an important limitation: 84.7% of original Qwen captions and 86.1% of original MiDashengLM captions mention neither tracked event under the frozen aliases. Replacing the entire memory with its donor yielded first-event agreement of only 54.4% and 52.5%. Full-audio first-event balanced mention accuracy was 78.5% on both models. This comparison supports transfer of the decision across binary output vocabularies; it leaves broad influence on open-ended acoustic description unresolved. Unmatched mentions can reflect other valid events or paraphrases.

From the repository root use final_event_k4/answer_format/run.sh with one idle GPU to reproduce the two gates and all eligible test runs in sequence. The runner verifies persisted output before resuming. The study Python can run final_event_k4/answer_format/measure.py to recheck all score, axis, writer and memory hashes, prompts, donors, recording IDs and token limits and regenerate both summaries on CPU.
