# How many orientations must be checked?

This CPU extension uses the same paired choices as the [storage test](RETENTION.md) and [short read](POSITIONS.md). It leaves every registered assessment, selected method and threshold unchanged. It was developed using the already observed 32 development quartets. Its targets and code are fixed before opening the new outcomes. This is a simulation with existing ground truth. No human review was commissioned.

## One yes/no decision for a measured collection

Does a given code lose at most five percentage points on the original paired task? The question is about the **observed set**, independent of any sampling interval. The [two count pairs](SELECTOR.md) in slot `s` give losses `d_s(0)` and `d_s(1)` in counts under its two possible orientations. One annotation identifies which source matches the first question in this slot. It fixes the orientation simultaneously for the other question, nuisance sources, presentation orders and fits. This requires a known complementary design and correct annotations apart from any specified error allowance. Neither arbitrary natural questions nor individual model judgments have this structure.

Initially add the smaller loss in each slot to get a lower endpoint and the larger to get an upper endpoint. After disclosing some orientations, use their actual losses at both endpoints. Use the original extremes on every other slot. Given `N` pairs, pass if 20 times the upper endpoint is at most `N`, fail if 20 times the lower exceeds `N`, and otherwise ask for another bit. At every stop, all still compatible assignments force the reported decision. Multiple inspections have no bearing on this deterministic guarantee. No claim about future recordings follows.

For robustness to at most `e` erroneous bits among the disclosed orientations, subtract the `e` largest possible downward corrections from the lower endpoint, and add the `e` largest upward corrections to the upper endpoint. Both endpoints are attainable by changing just those bits. If no influential unknown bits remain and the verdict is still unresolved, report this. We simulate truthful disclosures and evaluate both `e = 0` and `e = 1`. The latter asks for a certificate valid even if one disclosed bit had been wrong.

## Choosing a question

Only the **order** of requests uses hints. Guess the orientation yielding more paired successes for Matched. In a tie, predict the mean of the two losses. Sum the disclosed and predicted losses to forecast pass or fail. For a predicted pass, ask for the unknown bit giving the largest predicted reduction in the upper endpoint. For a predicted fail, ask for the one giving the largest predicted increase in the lower endpoint. Break ties by larger interval width and then by input order. Recompute after each reply. Skip slots where the two losses coincide.

For an offline check using every label, the least number of disclosures can be computed exactly. When the actual decision is a pass, revealing slot `s` reduces the upper endpoint by `max(d_s) - d_s(true)`. Take the largest reductions first until the upper endpoint passes. For a fail use `d_s(true) - min(d_s)`, with the strict inequality on the lower endpoint. With `e` possible mistakes, ignore the largest `e` reductions in any disclosed set before summing. For any fixed number of queries the largest reductions attain the greatest remaining sum, by comparing sorted entries at each rank. Thus these procedures compute the minimum number of labels for that particular measured outcome, or show that none can suffice. If all informative teacher hints are strict and correct, the guided policy follows this same order up to ties in impact, so it attains that minimum. Otherwise it may spend additional labels. The final interval remains valid even if every hint is wrong. Ordering by interval width alone minimizes the remaining width after any fixed number of error-free disclosures. That objective can differ from forcing a particular endpoint over the threshold.

The setting connects to [active testing](https://proceedings.mlr.press/v139/kossen21a.html), [sequential audits focused on disagreements](https://arxiv.org/abs/2609.17560) and [evaluation of Boolean threshold functions](https://arxiv.org/abs/1303.0726). The distinction here is the known shared truth under sound swaps. We can turn one disclosed source assignment into the exact effect on many pairs, with no stochastic model for its label. These observations are specific to this design. We do not claim a new general theory of thresholds.

## Locked comparisons

Use all eight Frame candidates and the three tested lengths per model (four, sixteen and the original selected length). This gives 11 separate deployments, with no labels carried over between them. Compare guided and widest-first with the optimum. For exact replies also give 20,000 random orders among the nonzero widths. All orders use the same exact stopping criterion. Report zero requests when the fully hidden verdict suffices. Any sum of requests across methods is for separate decisions, not the cost of simultaneously certifying an entire set.

Two examples were **chosen after seeing their old results**. The previous selector keeps the full Qwen record and eight MiDashengLM positions. A further halving of the first storage cost (Frame, Rebind) or the second position count (optimal with time correction) is ambiguous but acceptable on the full old key. On the 80 new sequential quartets we will report both examples regardless of whether they pass. All 160 slot orientations are initially hidden. The maximum tolerated loss is still five points. The original three-condition test, including confidence limits and gains on new questions, is separate. We do not use a test label to select any operating point.

## Try it

The [standard-library tool](audit_choice.py) accepts one table in the [selector format](SELECTOR.md), a candidate, and any already disclosed `[slot, orientation]` pairs in a list. The original count tables are independently anonymized. Use a key only for its corresponding table. The reported histories use the shuffled tables in `<model>/audit_count_dev.json` and `<model>/audit_count_test.json`. The separate [development](audit_dev.json) and [test](audit_test.json) reports include their keys for independent checks. Only the requesting procedure is prevented from seeing them all. Permuting the inputs has no privacy purpose.

```sh
a=final_event_k4/reuse
python3 "$a/audit_choice.py" "$a/qwen/storage_counts.json" rebind_2
python3 "$a/audit_choice.py" "$a/dasheng/length_counts.json" optimal_time_4 --errors 1
```

`next_slot` is zero-based in the supplied table. If it is non-null, request that orientation and add the resulting pair to a JSON list supplied as `--replies path.json`. A null next slot with an unresolved decision means the allowance precludes a certificate even with all useful bits.
