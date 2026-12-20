# Qwen training stability on the fixed natural recordings

## Why another sample of training runs?

We fixed this follow-up after scoring the two ten-fit replications, while the check on retrieval hardware was running. Qwen failed the original retention criterion. One parent, seed 2015, reached 48.64% online training accuracy over its second epoch and 4.30% paired accuracy on the 32 development quartets. Its compiled Wide and supervised Lab descendants scored 3.875% and 3.625% on the 100 natural recordings. The remaining nine Lab fits scored 63.25% to 69.375%. The ten-fit result includes them all. Nothing in this follow-up changes it or the original six-fit decision.

This is a prospective test of **fitting variability conditional on the same data** after identifying a concern specific to Qwen. It cannot confirm a generalization claim on unseen recordings. Do not pool the new fits with the prior 6, 10 or 16. Do not use this Qwen-only study for a new two-model decision.

## Fixed sample size and procedure

Use exactly 30 new Qwen Matched runs with seeds 3101 through 3130 and 30 independent Wide/Lab lineages with seeds 4101 through 4130. A population incidence of 10% gives a 1 − 0.9^30 = 95.8% chance of seeing at least one failure in 30 independent attempts. This is a recurrence check. It need not estimate rare failures precisely.

Use the same 192-mixture reference training, 1,344-mixture Fixed training and full-width conversion, and four epochs on the 472 supervised support recordings. Keep optimizer, duration, layout and batching rules unchanged. Train every Lab descendant, even if the parent fails. Use a single RTX A6000 throughout this study with the same account lock. If interrupted, recover the latest verified optimizer state for Lab or rerun the incomplete fit with its original seed.

Count a flag if **online single-question accuracy over the entire second training epoch is at or below 50%**, before compilation or use of human labels. Both supervised mixture schedules have balanced binary answers. Use the last 192 four-question steps for Matched and the recorded second-epoch training accuracy for Fixed. This rule is motivated by the first ten fits. It uses no development or evaluation outcome in the new sample. We will report the number of flags on each side, the one-sided 95% upper binomial limit under independent random initializations and the performance of every fit. This flag need not cover all forms of low performance.

Lock every trained weight and the flags before scoring. Reuse the same projected inputs and the same 50 intact recording exchanges on the 100 balanced files. Separately score the same 20 unbalanced files with ten intact exchanges. Write and read run in separate processes. Keep both layouts. Each individual fit uses one four-vector record per read. Use the ten-fit study's definitions and random seeds for 100,000 bootstrap draws, resampling exchanges across all methods together, Matched and Lab independently, Wide and Lab together. Give the original, unfiltered comparisons priority. Show the five task criteria and separate Wide and raw-audio checks. No early stopping or choice of checkpoint based on these results is allowed.

## What would a single training retry cost?

As a secondary calculation, draw two different fit indices in order from a family. Use the first fit unless it was flagged. If flagged, use the second even if it too was flagged. Apply this rule to both families. Estimate the mean over all ordered pairs, with one additional training attempt per flag. For Wide and Lab keep the same parent choice. A retry is a training decision. Retrieval never averages predictions.

Report the expected change in original and follow-up paired accuracy and the expected number of attempts. For uncertainty resample the 30 training attempts before forming ordered pairs within each draw. The 870 ordered pairs are dependent. Keep observations that motivate the rule in a separate descriptive ten-fit calculation. If no new attempt is flagged we have no new evidence about the effect of retrying. An empirical bootstrap cannot generate an unobserved failure.

[Original follow-up design](review_protocol.md) · [Results of the first ten fits](evidence/review/human.json) · [Signed directions in human questions](review_scope.md)
