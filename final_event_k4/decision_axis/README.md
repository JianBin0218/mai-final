# Causal use of an original-answer coordinate

A frozen K=4 writer hears a recording and sees a first event question. Its native reader then receives the four vectors and either the original question or a different event question. For each writer and seed we estimated a single direction using 48 ESC training quartets. Within the same training recording we contrasted questions with positive and negative answers. On test, we kept the follow-up question, its truth value and all orthogonal coordinates fixed, replacing only the recipient's scalar projection by one from a recording with the opposite original answer. The sham moved the representation by exactly the same distance along a train-derived orthogonal direction. Donor construction and analysis thresholds are in protocol.txt.

The table shows how much more frequently the reader answered the follow-up with the donor's **original** answer after the coordinate transplant than after the sham edit. Values are percentage points with 95% paired source-quartet intervals. ESC was the prespecified primary domain. The other domains were secondary.

| Frozen model | ESC | DESED | FSD50K |
| --- | ---: | ---: | ---: |
| Qwen2-Audio | +84.6 [78.4, 90.4] | +54.8 [46.0, 63.5] | +58.9 [49.0, 68.5] |
| MiDashengLM | +81.3 [75.7, 86.8] | +68.6 [63.9, 73.4] | +55.2 [44.9, 65.3] |

On ESC, original-answer classification from the scalar alone was 93.0% for each model. On FSD50K, original → transplant → full donor agreement with the donor's first answer was 20.7% → 79.7% → 79.3% for Qwen and 21.1% → 77.9% → 78.9% for MiDashengLM. The transplant-minus-sham effect had the same sign at each seed for each model. The training split-half cosines ranged from 0.976 to 0.995 across six fits.

This establishes that native follow-up responses can be steered through one train-estimated coordinate under these binary event prompts. Accuracy on the second event is a different outcome. Ground truth is used to assign donors, the selected scalar edits have substantial norm, and the intervention does not establish that other acoustic evidence was erased or that the direction is unique.

Run final_event_k4/decision_axis/run.sh with one idle physical GPU to recompute the six fits and tests sequentially in the study environment. Run final_event_k4/decision_axis/analyze_axis.py with the study Python for the CPU audit of donor joins, waveform identities in the manifest, tensor reuse and persisted score fingerprints, followed by the seed table and source-quartet bootstrap intervals. The evaluation program verifies waveform checksums before scoring.
