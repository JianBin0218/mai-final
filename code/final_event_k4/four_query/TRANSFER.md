# Can four stored vectors carry answers about names absent from writer fitting?

This is a second prospective study, prompted by a failure in an older evaluation. It leaves the [first confirmation](PLAN.md) unchanged. We fixed this design from metadata before obtaining or scoring the new waveforms. Both backbones, all six fits and all eligible groups will be reported regardless of any other outcome.

## Reason for the test

Fixed trains a constant-cue writer on four-bit coordinates. On Qwen it achieved 42.01% paired accuracy on the earlier 64 withheld-name quartets, versus 50.90% for the original-question Matched reference. Using the same learned parameters with uncompressed encoder outputs increased that 42.01% to 52.56%. Replacing only the pooled values gave 52.21%, and replacing only the attention scores gave 42.15%. Those are retrospective observations. The full-width variant on the 80 already evaluated familiar-name groups gave 69.01%, close to 69.08% with the same new encoder pass and four-bit pooling. The original Fixed confirmation used different encoder hardware for Qwen. Its result remains 69.28%.

## New sources

The [list of 80 source quartets](evidence/transfer/parents.json) has SHA-256 `068491e61caa0b733053d683808645d72e98fcd030fbdda5bc582fbcad0b31ca`. The [metadata selection](transfer_sources.py) uses seed 2026121901, 320 distinct FSD50K parents, 320 distinct uploader hashes and 31 distinct stems. It excludes parent IDs and known uploaders used earlier, including the 80 familiar-name groups. Require one target label from the two previous withheld inventories, none from the familiar list, 0.30–5.00 seconds, and distinct label families within a quartet. These names have appeared in previous evaluations. None of their exact stems occurs among the 49 writer-training stems. Related concepts may occur in training or pretraining. Source identity and uploader separation cannot guarantee independence of recording content.

Verify downloads against the selected SHA-256 hashes. Omit entire quartets containing duplicate decoded audio within this cohort or against the 6,300 earlier PCM fingerprints. Do not replace files or remove groups based on any answer. Use the same centering, RMS normalization, quartet-wide gain and two five-second slots with a 0.25-second gap as in the first confirmation. Each of the four mixtures changes one sound relative to each of two neighbors. Treat the metadata assignments as ground truth. Incidental sounds can invalidate some negatives.

## Intervention

Reuse both previously selected epoch-two cropped writers for seeds 17, 23, 41, 53, 67 and 79. No tuning or training. Each mixture has one encoder output X. Finish all question-independent records before running a reference with question text. Keep four BF16 vectors, layout, shared timing geometry, frozen reader and one direct call per request. Compare the following at the same stored size.

* **Fixed** uses four-bit keys and four-bit values. **Full width** folds the scoring map back into encoder coordinates and pools X. The additive constant due to centering cancels in the softmax. The full-width writer can discard the transform after compilation.
* **Keys only** uses the full-width scores with four-bit reconstructed values. **Values only** keeps the four-bit attention weights and pools X. All four variants share the fitted scores, temporal prior and output affine parameters.
* To split the value effect further, let Y be the Fixed mean before its affine map, V the mean of X with Fixed weights, and S the projection of V onto the affine space of the retained PCA basis. Use S to restore just the in-span component, and Y + (V − S) to restore just the residual outside that span. These are descriptive diagnostics. Their vector changes sum to V − Y before rounding. Accuracy differences need not add.
* **Quarter prior** pools X using only the same temporal bonus and softmax, with no learned scorer, gain or offset. Report the direct original encoder sequence as a longer-input reference and Matched as the reference for retention and redirection.

## Decisions

Apply the same test as the first study. Success requires the correct answer on both sides of a sound substitution in the same answer order. Evaluate both orders independently, breaking exact ties in favor of A. M uses the original question, P redirects to a question in the other slot. M and P coincide for question-independent records. With the same six seeds and per-quartet weighting, the Full width claim requires **both models** to satisfy all three lower limits of paired 95% intervals.

1. P minus Matched P is above zero.
2. M minus Matched M is at least −5 percentage points.
3. Single-question accuracy exceeds 50%.

Test the **Qwen mechanism** separately. Require positive lower limits for all three paired differences in P, Full width minus Fixed, Values only minus Fixed, and Values only minus Keys only. Report the same differences on MiDashengLM descriptively. Neither result can compensate for failure of the other test.

Use 20,000 paired intact-quartet resamples and the 2.5 and 97.5 percentiles with the original generator seed 2026121410. The main test holds fits fixed. A second analysis also resamples six fit indices with replacement, pairing across methods and using the same indices on all quartets in a draw, with seed 2026121411. Show both decisions. Intervals are pointwise. Average decisions across fits, never logits. Report equal-name weighting, omission of the pilot seed and transitions in pair correctness as sensitivity checks. No method can be selected on this cohort.
