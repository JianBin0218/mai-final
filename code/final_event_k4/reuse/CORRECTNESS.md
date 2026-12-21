# When does reading the rest improve an answer?

The [locked rule](SUFFIX.md) tries to preserve the full decision with fewer transferred bytes. Preserving an incorrect decision is different from improving accuracy. We add this secondary analysis after seeing the controlled feature results, including the accuracy of half, full and selective policies. We specify the analysis before examining the [separate human test](FIELD.md). There are no changes to training, reader, packet, gaps, prompts, choices or joint decisions. All inputs are the same archived logits. The gap policy has **already read half**. It cannot decide before the first read.

## Fixed comparisons

Keep the number $k$ of extra requests selected by the original rule in **each** stratum separately. The stratum is one writer fit and one option layout within a quartet ($n=16$) or a human recording ($n=4$). Among the $n$ binary answers, an extra request replaces the half-file answer with the full-file answer, even if this hurts. We compare the rule to a uniformly random subset of exactly $k$ requests, taking its expectation, and to the best attainable accuracy with exactly $k$ requests selected after knowing all labels and answers. The references know $k$ for matching only.

The main quantity here is the change in accuracy on **both** members against stratified random. Compute it for every model in all three cohorts, reporting paired 95% group and crossed intervals using the original draws. Only call an advantage for a cell if both lower endpoints are strictly positive. A general claim would require all cells to pass. We also report single accuracy, correcting an error, introducing an error, stopping at half and always reading in full. Each oracle optimizes its own objective. It is not a deployable policy. Intervals do not include sampling noise from a random assignment because we integrate over all assignments.

## Exact arithmetic

For each edge $(i,j)$ between paired requests, $H_i$ and $F_i$ indicate correctness at half and full. Sample without replacement. The expected chance of a correct pair is

$$\frac{(n-k)(n-k-1)H_iH_j + k(n-k)(H_i F_j + F_i H_j) + k(k-1) F_i F_j}{n(n-1)}.$$

Averaging over edges remains valid for overlapping edges. The 16 requests per quartet form eight disjoint pairs. For each edge the attainable scores at cost 0, 1 and 2 are $H_iH_j$, $\max(H_i F_j,F_i H_j)$ and $F_iF_j$. Maximize their sum at exact total cost $k$ by dynamic programming. A human recording has four edges joining the two yes questions to the two no questions. Exactly enumerate the subsets of four requests. Each edge counts twice in the original test, so its normalized weight is one quarter. Each request belongs to equally many edges.

For singles, random accuracy weights $H_i$ by $1-k/n$ and $F_i$ by $k/n$. The oracle takes the $k$ largest values of $F_i-H_i$ including negative ones if necessary. Report fixes and harms as shares of **all** requests. Their difference is the net change against stopping at half. Among the changed answers under binary decisions, every disagreement either fixes or harms. Their sum is thus the number of disagreements resolved by fetching, regardless of which answer is right. We show why an agreement improvement can coexist with a small, zero or negative accuracy effect.

[CPU implementation](correctness.py) and [enumeration tests](test_correctness.py). This comparison is exploratory for the controlled sources. It does not revise any primary success condition.
