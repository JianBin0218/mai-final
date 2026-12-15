# What a pattern of answers rules out

This is a mathematical consequence of the crossed test. We developed it after the original study and during collection of the new one. It does not change an endpoint or select a read rule. All rates below are fractions. Indices for answer order, seed and group are suppressed. Choose a writing slot, hold its source fixed and switch the other source. Use two complementary questions about each slot. For each of the two recordings the result is a two-by-two grid of binary answers, with writing questions on the rows and target questions on the columns. The row truths $w$ stay fixed. The column truths swap. All averages in this note use equal weights.

## An upper bound from the signed measurement

Call a grid F when both columns reproduce $w$, R when both reproduce $1-w$ and 0 otherwise. Let $f,r$ be the frequencies of F and R, $S=f-r$, and $P$ the rate of answering a fixed target correctly on both recordings. Let $B$ denote success on both target questions on a single recording.

$$
 B\le 1-f-r,\qquad
 P\le 1-f-r+\tfrac12 \Pr[\{g_0,g_1\}=\{F,R\}]\le 1-\max(f,r)\le 1-|S|.
$$

In F and R each row gives the same answer to two questions with opposite truth, so $B$ is zero in either grid. For $P$, a single F or R grid limits success to half the entries. Two F grids or two R grids limit it to zero because all four answers are unchanged. One F and one R give exactly one correct pair per row. Two unrestricted grids allow all four pairs. Average these cases to get the first ceiling for $P$. The probability of an F/R combination is at most twice the smaller frequency. The inequalities hold for each complete set of grids and hence for the full weighted average. The two coarser bounds using $f,r$ or $S$ alone can both be tight. Pair minority grids with majority grids and make all unrestricted grids perfect. With only $S$ known, set the minority frequency to zero. At $S=0$, perfect responses and an always-yes rule have paired success one and zero respectively.

## A tighter check without target labels

For each fixed writing row, let $c_t$ indicate that the two target responses on recording $t$ are identical. Let $o$ be one only when both rows are constant across columns and the constant changes between the two recordings. Define

$$
 C=\mathbb E\left[1-\frac{c_0+c_1}{2}+\frac{o}{2}\right].
$$

Then $P\le C$. A single constant row can pass at most one column. Two such rows pass no columns if the constant persists and one if it flips. Two nonconstant rows can pass both columns. Each ceiling is attainable using the information retained by this check. It requires the pairing and the guarantee of complementary labels, without requiring which labels are positive. Applying it row by row can only tighten the first grid bound. For instance, two different questions can elicit the same answer no matter which event the writer was asked about. This can rule out high accuracy even at $S=0$.

There is also an exact partition of the **paired** mistakes. A pair can keep the original truth twice, keep its complement twice, or flip in the wrong direction. The remaining pairs are correct. These two kinds of persistence across files are distinct from F and R, which measure four answers within one file.

## When a reusable code is enough

Write $M_0$ for old-question paired accuracy and $P_0$ for redirected paired accuracy of the old system. Let $M_c$ be paired accuracy when a proposed memory $c$ and its read function use the current question only. Under the complete, equally weighted test, $P_c=M_c$ exactly. For each target the same two recordings, truth values, layout and query occur in both sets of trials. The irrelevant initial question only duplicates the latter. This equality is a property of the evaluation design. It holds even for a useless code.

With the old row ceiling $C_0$ and signed loss $L=M_0-M_c$,

$$
 P_c-P_0\ \ge\ M_0-L-C_0\ \ge\ M_0-L+|S_0|-1.
$$

Consequently, any current-question read that loses at most $\epsilon$ on the diagonal must improve transferred paired accuracy when $M_0>C_0+\epsilon$. This is a sufficient condition for the empirical rates. Confidence intervals for the original and new contrasts are still required. Near-zero dependence by itself gives no guarantee. The choice of a representation that preserves $M_0$ is the substantive empirical step.

A conservative check on $L$ uses no new labels. Let $d$ be the fraction of all original-question pairs in which the baseline gave two different answers and the code changed at least one answer. A lost pair must be among these, so $L\le d$. If the original paired score is known, $M_0-d-C_0$ lower-bounds the transferred gain. A large $d$ can coexist with a small actual loss if the changes correct earlier mistakes. We report this check separately from the registered comparison.

These bounds assume complete complementary substitutions and binary answers. They do not extend the grid statistic to DESED, arbitrary dialogue or an unknown mixture of positive and negative answers.

## Checks

`bounds.py` counts events independently and checks the published scorer on every combination of group, seed, method and timing. `test_bounds.py` checks all 256 binary grids over two files under both orientations of the fixed source. It checks sharpness for each possible pair of F/R counts, the 16 two-row patterns, the loss inequality, ties and synthetic full studies.

The 64 earlier sequential quartets give the following percentages for Matched, averaged over six writers. The row bound uses the observed collision pattern.

| Model | Original pair | Ceiling from signed score | Row ceiling | Observed new pair |
|---|---:|---:|---:|---:|
| Qwen2-Audio | 69.45 | 31.30 | 8.54 | 6.77 |
| MiDashengLM | 66.59 | 40.10 | 11.38 | 5.51 |

The empirical margins between original paired accuracy and the row ceiling are large enough that a five-point loss still implies a strict gain on these data. All figures in this table derive from the earlier study and use none of the new test recordings.
