# Can one published score settle a reuse decision?

This is a **retrospective certificate**, developed after the feature results on the 192 additional quartets. All four policies and both cohorts were already fixed. This check cannot change the task scores or overturn a failed test. It explores how much information an independent checker needs to verify the original decision. We never use it to choose which questions to answer.

## Information contract

Imagine a benchmark owner who releases the grouping of sound substitutions, all systems' discrete responses and a lower bound on the old Matched system's original paired score. For example, an owner who has measured 49.015% on that very set can publish “at least 49%.” The checker receives no per-item correct answers. Each slot must have one positive source for each of its two target questions, with opposite answers for the other target. The assignment must be shared across the other source, writers, layouts and methods. The owner must have measured the old system on the **same recordings and repetitions**. A result on an earlier sample is insufficient.

The [independent program](aggregate_bound.py) accepts an unordered table of counts under the two possible orientations for every slot. It reads neither the prompts nor the reference answers. Within each slot we canonicalize the two columns together for all methods. Reversing any subset of hidden orientations at export cannot change a byte of this table. We deliberately assume no relation between the orientation of one slot and that of another. The four policies are Frame, the full Adaptive packet, the half read and fixed selective retrieval. Only the latter three use per-recording directions. Each comparison uses its own model and cohort, with no information transferred from the other model.

This simulates a partial release, using benchmark answers that are available to the full evaluation. The coarsened score and the predictions themselves can reveal information about the correct answers. For instance, with an excellent old model, very few changes to the assignments of its high-agreement slots will be possible. This is neither an annotation-free benchmark nor a privacy mechanism. Group construction already uses source annotations.

## What to run

From the project root the following command needs Python and NumPy, without any audio, model or other result files. The integer after `--floor` is a lower bound in **percent**, rounded down.

```sh
a=final_event_k4/reuse
taskset -c 0-3 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 "$a/aggregate_bound.py" "$a/qwen/aggregate_repeat.json" selective --floor 49
```

Omit the floor to compute a sufficient threshold before seeing any score. Add `--crossed` to repeat with writer resampling. The same command works with [Qwen repeated](qwen/aggregate_repeat.json), [Qwen new](qwen/aggregate_novel.json), [MiDashengLM repeated](dasheng/aggregate_repeat.json) and [MiDashengLM new](dasheng/aggregate_novel.json) count tables. The [report program](aggregate_report.py) separately exports each table and compares its conclusions to the key. It uses the registered 20,000 group draws and the paired crossed draws. See [Qwen results](qwen/aggregate_bounds.json) and [MiDashengLM results](dasheng/aggregate_bounds.json).

## Derivation

In slot $s$, let $m_s(h)$ count old original successes under orientation $h$. There are 32 scaled units per fit, six fits and two slots per quartet. Deterministic predictions repeat across fits. The denominator of the old rate is therefore $N=192\cdot 2G$ for $G$ groups. With a disclosed lower percentage $v$, every admissible key satisfies

$$\sum_s m_s(h_s) \ge \lceil Nv/100\rceil.$$

Start from an orientation maximizing the old score in each slot. Switching a slot costs $c_s=|m_s(1)-m_s(0)|$ old successes. The total cost cannot exceed

$$B=\sum_s\max_h m_s(h)-\lceil Nv/100\rceil.$$

The cost constraint is on the original sample. Keep it fixed throughout resampling. For each draw, count the effect of each switch on each statistic, using this draw's group and writer multiplicities. Let $z$ be the starting statistic in scaled counts and $a_s$ its decrease on switching slot $s$. Its minimum over feasible keys is bounded below by

$$\left\lceil z-\max_{0\le x_s\le 1,\ \sum_s c_s x_s\le B}\sum_s a_s x_s\right\rceil.$$

Every feasible binary vector is feasible for this relaxation. Integer outcomes justify rounding up. Take all free beneficial switches. For positive costs take positive gains in descending order of gain per unit cost. Exchanging equal amounts of cost from a lower to a higher ratio proves optimality for fractional switches. Floor the total budget to a multiple of the common divisor of the positive costs before relaxing. The implementation uses exact integer comparisons, division and rounding. With costs at most 192 the smallest difference between distinct ratios is at least $1/192^2$, so scaling by 65,536 before flooring preserves strict order. For an upper bound apply the same procedure to the negated statistic.

This gives a lower and upper vector for all replicates. Their 2.5th percentiles enclose the **lower endpoint** of every feasible key's percentile interval, by monotonicity. These are bounds on one endpoint, not a new sampling interval. The optimizer can switch keys between draws and metrics, so the bound can be conservative. Sorting takes $O(G\log G)$ per statistic and draw. Cumulative sums let the checker search all whole-percentage floors without repeating that sort.

A guaranteed pass requires the lower bounds on new paired gain, original paired change and new single accuracy to be respectively above 0, at least −5 and above 50. A guaranteed failure requires an upper bound to violate at least one check. The checker abstains otherwise. The minimum sufficient whole percentage is specific to this relaxation. Smaller disclosures can sometimes suffice with stronger inference.

## Checks and scope

[Tests](test_aggregate_bound.py) compare the fractional optimizer to enumeration of exact rational corner and edge solutions. For a three-quartet fixture we reverse all 64 possible slot orders, enumerate every answer key and check both sets of bootstrap bounds. We also test exact success boundaries, a guaranteed failure, an impossible floor and disagreement with a deliberately hidden reference. The independent checker reproduces the *empirical decision rule*. It makes no coverage guarantee for future samples or unfamiliar question structures. The last 80-file human test is outside this derivation.


## An actual ambiguity

For Qwen on the 64 further-name quartets, the old rate is 33.984375%. Its floor is 33%, not 34%. At this disclosure the original Frame decision is unresolved. To test whether this is a computational artifact, the checker constructs the lowest attainable original count satisfying the floor. It solves two integer knapsack problems at that count, maximizing and minimizing the *point* change on original pairs. It then evaluates both candidate assignments under the complete 20,000-draw rule. When their decisions differ, it returns both as verifiable witnesses.

For Frame those assignments each have 8,112 old successes in 24,576 scaled units (33.0078125%). They give original-change lower endpoints of −4.52 and −7.24 points respectively for group resampling. One assignment passes and the other fails. Both are hypothetical, distinct from the actual key. This proves ambiguity under the released lower bound for the group decision. We obtained no opposite-decision witnesses for the crossed sensitivity check. The same 33% disclosure certifies the full, half and selective policies on both resampling schemes. An owner able to release even less information could answer one threshold question for that cohort and policy.


## One binary confirmation for both models and both cohorts

There is a stronger way to run the check. The [joint checker](one_bit.py) requires only the four unordered JSON tables and [the optimizer](aggregate_bound.py). It asks whether the **pooled** old Matched original paired accuracy across those same two models and 192 quartets is at least a computed threshold. Every quartet has equal weight for each model, so the two 128-group cells each have twice the weight of a 64-group cell. It does not pool the new methods' results.

Write $H_i$ for the largest possible old score in cell $i$ over the two choices for every slot, $w_i$ for the cell's fraction of all trials, and $v_i$ for the sufficient lower bound in that cell. Use the largest threshold across full, half and selective reads and both resampling modes. Then $H=\sum_i w_i H_i$ upper-bounds the pooled old score $M$. Each summand $w_i(H_i-M_i)$ is nonnegative. Thus

$$M \ge H-\min_i w_i(H_i-v_i) \quad\Longrightarrow\quad M_i\ge v_i\quad\text{for every }i.$$

Using independent maxima is conservative if the two models need different orientations to attain their maxima. The program rounds the required pooled score **up** to a tenth of a percentage point and uses integer arithmetic for thresholds. This gives a sufficient question even if the answer key is otherwise unknown. A negative reply does not settle the decision.

```sh
a=final_event_k4/reuse
taskset -c 0-3 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 "$a/one_bit.py" "$a"
```

On the actual counts the derived question is whether that pooled old score reaches **45.4%**. The answer is yes (45.8632%). This suffices for all three task checks separately in each cell, policy and resampling mode. The pooled observation constrains how many truth assignments can change at once, even though it determines no single assignment. Flipping any one slot in both models lowers the pooled score by at most $100/384$ points. From the recorded key, every such change leaves at least 45.60%, still above the cutoff.

We already knew the full scores when designing this test. The extracted two-script demonstration recomputes its entire conditional question from the counts alone. It is a mathematical implication for these recorded decisions and draws, not a prospective evaluation of how public benchmark owners might answer.

The [full-key audit](aggregate_check.json) contains information intentionally absent from the small demonstration. To check the separation, run the [packaging test](../paper/reuse/one_bit_package.py) with `--verify` from the project root after generating the full reports.

## Could we have left out even that one reply?

For the unordered tables alone, no. Reverse the answer assignment for all slots in both models together. The table is unchanged, but new single accuracy $a$ becomes $1-a$ on every resample. A lower percentile above 50% in the original key becomes an upper percentile below 50% in its complement. One key passes and the other fails for every passing read here. This is a necessity argument for the **given information contract and data**. It assumes the checker has no acoustic, textual or semantic information about which side is correct. It gives no universal guarantee that one bit will suffice elsewhere.

The [separate count audit](key_volume.py) retains the orientation alignment across readers on the owner's side. Let $H$ be the maximum pooled success count with the same assignment in both models. A switch at slot $s$ costs $c_s$, the absolute difference of the two summed counts at that slot. For any target $b$ the number of keys attaining it or more is the sum of coefficients up to degree $H-b$ of $\prod_s (1+z^{c_s})$. This polynomial counts subsets with multiplicity, so equal old outcomes in a slot contribute a factor of two. We use exact integer additions and check the result on smaller enumerated examples.

Here $H=67,768$ and $b=66,946$ in scaled units. The affirmative response leaves 9,153,713,854,417,485,616 of the $2^{384}$ keys compatible with the constraint. Knowing the exact old count would leave 3,187,152 possibilities. A message can be a single binary answer and still eliminate nearly all possible assignments. The owners' counts are available in [key_volume.json](key_volume.json). The two-file checker neither uses the joint alignment nor computes this audit.
