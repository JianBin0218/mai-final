# Within-record contrasts for a four-position writer

This development check follows the [full-record fit](SHORT_READS.md). It was specified before examining the new outcomes. There are 48 old mixtures in the same 12 development quartets. Temporal means alone are weak in Qwen. The fitted vectors often order two sounds correctly but give inaccurate binary responses. We test whether explicitly preserving changes between different parts of the recording during fitting is useful.

## Development observations

We examined scores of the seed-17 full-record fit. With 40 steps the Qwen Direct margins order the true recording ahead of the other in 90.6% of paired comparisons (each option order scored separately, no credit for ties). Median-adjusted binary responses succeed on only 54.2% of pairs with leave-one-group-out global thresholds. A diagnostic threshold using the median of **the target question's four recordings in its own group** gives higher scores. It is unavailable to our systems. The median for the same stem from other development groups did not give a comparable improvement. We include [the calculation](window_report.py) as a development diagnostic. It makes no assumption that an individual user can supply another sound with opposite truth.

## One pair of descriptions per recording

Only the frozen acoustic features and the fixed seed-17 writer suffix are needed. Divide the acoustic sequence at its midpoint, with the extra position, if any, going to the second half. Independently ask the frozen full reader to name the most distinctive sound on each half using the short-answer protocol. Insert each generated description into a generic yes/no question asking whether a sound like it is present. This can generate relevant names. No evaluated questions or annotated vocabulary are supplied. Keep both descriptions even when they are identical. Never assume a generated sound is really present in either half. The teacher determines its response separately on each input.

Optimize four BF16 inputs. The entire recording corresponds to all four, the first half to the first two and the second half to the last two. Initialize at means as in the previous native fit. Begin with eight updates on the three original generic suffixes and the full recording. Each subsequent four-step cycle fits the following in order.

1. Full recording, generic suffixes.
2. Both halves separately, generic suffixes, including a term for their difference.
3. Full recording, one generated question in two option orders and a version ending in the writer inputs.
4. Both halves separately, the same generated question and the same difference term.

Alternate the two generated questions by cycle. No other record enters an optimization. At all steps compare teacher and student hidden activations on each suffix using the seven depths, suffix weights and scaling of the earlier full-record fit. Let the error be the difference of unit-RMS states. On a pair of windows, add half the squared error of the **change** in states, weighted by the reciprocal of one plus a quarter of the average absolute teacher component. For generated questions also add 0.03 times the mean squared error in tanh of the yes margin divided by four. On two windows include half the squared error of the change in those transformed margins. All terms refer to model outputs without gold supervision. Use 72 Adam updates with initial step 0.065 times the starting RMS, decaying to 12% on a cosine schedule. Save evaluations at steps 0, 8, 36 and 72. The losses alternate between different targets. Only checkpoints using the same full generic objective are directly comparable.

The final read receives exactly four BF16 inputs with the ordinary dense positions. There is no access to the descriptions, teacher, source, earlier user question or per-record side information. The Direct reader sees four vectors once. Rebind uses four positions in the writer and four in the reader. This per-record write has a substantial computation cost.

## Scope and follow-up

This is an exploratory comparison of a complete proposal, following other screens. Multiple settings are inspected. Keep both readers, raw and leave-one-development-group-out median adjustments, and show all four snapshots. Use the best observed post-warmup paired score in each model only as a development screen. Require being within five percentage points of the corresponding seed-17 Matched reference in **both** models to expand. If so, run a control with the same update schedule using the three generic prompts throughout, without the generated margins. Then freeze model-specific choices on the old material before any further four-input evaluation. Even a successful screen does not establish retention on independent recordings. No test result from this extension changes any original plan.
