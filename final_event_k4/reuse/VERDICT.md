# Checking an interval decision before disclosing the entire answer key

The [empirical audit](AUDIT.md) checks a single loss threshold. Here we ask how many disclosures would suffice to reproduce the **full group-bootstrap decision** already specified in the [primary test](PROTOCOL.md) and [human question check](CROWD.md). This secondary CPU simulation does not choose an operating point or change the evaluation. We freeze this document and the programs before examining any results on the new groups. Predictions and labels are already collected or planned independently. We do not stop model evaluation early.

## What the auditor knows

All fixed predictions, group membership and the structure of the task are available. There is no label lookup in [the request program](verdict.py). Every row lists the effects of each possible assignment on each endpoint, alongside the old model's original paired successes under the same assignment. The alternatives and rows are permuted for the simulation. Both models must use the same alternative on a row. The full answer keys are kept in separate replay reports. This separation simulates disclosure and provides no privacy protection.

* On the 80 familiar sequential quartets a unit is one of 160 target slots. It has two orientations. One bit fixes the truth for the two target questions across sound substitutions, both nuisance sounds, all initial prompts, layouts and fits. The two units of a quartet always receive the same bootstrap weight.
* On Clotho-AQA the 198 recordings were **already selected using majority labels**, and the auditor knows each file has two positive and two negative answers. There are six choices of which two are positive. A disclosure is the entire four-answer key of one file, not one bit. We enumerate the eight valid triples anew under every possible choice. We keep both files of a memory exchange in the same bootstrap draw. This is a question about withheld details on an already balanced subset. It gives no estimate of the cost of obtaining this subset, initial votes or task structure.

The controlled test has three criteria per model. The human question check adds comparisons with text and exchanged bytes, making five. We check Qwen alone, MiDashengLM alone and their conjunction, independently resetting all disclosures. We use the full-size method originally fixed for each model. Each unit effect is a signed count divided by 192. On a controlled slot there are 48 original paired trials, 96 new paired trials and 192 new single trials. On a balanced recording there are 96 paired and 192 single trials. These counts include both layouts and all six fixed fits, with deterministic outputs broadcast. For a difference we subtract under the **same** hypothetical assignment.

## Why the limit is sharp for each criterion

Let `v(s,h,j)` be the score contribution to criterion j if unit s has assignment h. Let `w(b,s)` be the weight of that unit in group resample b, after averaging fits. The lower endpoint is the linear 2.5 percentile over b of the sum over s of `w(b,s) v(s,h_s,j)`. For disclosed rows use their actual contribution. For every other row use the smallest contribution under any compatible assignment. This produces a lower bound on every resample, since all weights are nonnegative. For this single criterion **the same minimizing assignment works for every resample**. It attains the bound on the percentile by monotonicity. The same argument with maxima yields the sharp upper bound. This needs independent choices between units given the structural information. It does not extend in general to an analysis reweighting seeds across resamples. There the minimizing orientation might depend on those weights.

With 20,000 resamples the linearly interpolated endpoint is (order statistic 500 + 39 times order statistic 501) divided by 40, using one-based ranks. We compare integers using a common denominator of `40 × 192 × units`. Passing requires a positive lower endpoint for the paired gain, at least −5 points for the original pair change, above 50% for new single accuracy, and on the human test positive lower endpoints against text and swap. The full key must reproduce the corresponding archived endpoints to within 1e−10 percentage points and give identical decisions.

* Return pass if every worst-case endpoint passes. This is necessary and sufficient for every completion to pass.
* Return fail if any best-case endpoint fails. This suffices to prove failure under every completion. Some joint failures require more information under this rule, because the best assignment for one criterion can conflict with that for another.
* Otherwise request one more unit. The intervals only narrow as replies arrive. We assume correct responses for this simulation. The earlier one-error analysis applies only to the empirical audit.

These are exact statements about the decision of a specified resampling algorithm on these observations. They do not turn the bootstrap into an exact population confidence procedure. There is no stopping based on estimated precision from a changing subsample.

## Orders and reporting

Exclude criteria already decided with no labels and skip units with no remaining variation. The widest-first reference sorts by summed interval width of row contributions. The random reference uses the same initial set of rows in 128 uniform permutations. Report the median count and retain all counts. For speed we locate the first forced prefix of each random permutation by bisection and verify the two adjacent decisions. The guided and widest-first procedures query sequentially.

The guided order uses a proxy key. For each unit, maximize the sum of original Matched paired scores across the models being audited. Average tied maximizing alternatives. Compute the predicted lower endpoints. If they all pass, seek to bring each pessimistic limit to its threshold. Otherwise seek to bring the optimistic limit below threshold on the criterion with the largest predicted shortfall. Starting with these gaps, approximate the change in a percentile by the change in the ordinary mean when substituting the proxy for an extreme. Repeatedly choose the unit with the largest summed reduction in remaining gaps, clipping each improvement to its gap, and subtract its estimated contributions. Use interval width then supplied row order to break ties. This gives a fixed order even when the proxy is mistaken. Only the exact endpoint procedure can stop the audit. An adversarial proxy can waste labels. We make no optimality claim for this order.

## Replay

After the ordinary reports exist, run the following on CPU in the project root with NumPy, one numerical thread and cores 0–3.

```sh
a=final_event_k4/reuse
taskset -c 0-3 python3 "$a/test_verdict.py"
taskset -c 0-3 python3 "$a/verdict_report.py" fsd human
taskset -c 0-3 python3 "$a/verdict.py" "$a/verdict_fsd.json"
taskset -c 0-3 python3 "$a/verdict.py" "$a/verdict_human.json" --model qwen
```

Use `--replies replies.json` with an array of `[row, alternative]` disclosures, both zero-based. The simulation provides complete keys and sequential transcripts in `verdict_fsd_report.json` and `verdict_human_report.json`. The randomized replay is isolated from the request program. The [tests](test_verdict.py) include exhaustive enumeration of small partially hidden keys, fixed decisions, ties, shared labels, contradictory model requirements, strict and weak inequalities, direct precomputed-logit scoring and sequential versus batched stopping.
