# How many background reads does a decision need?

This CPU analysis concerns only [the reference rule](BACKGROUND.md). It has no role in selecting a method or threshold and requires no extra model predictions. The algorithm sees scores for one question, one configuration and one target at a time. Rank ties always give no. Fixed-size bank profiles and the complete-bank threshold remain available for repeated use.

## First request with no profile

The ordinary decision compares the target score with the 24th smallest of 31 background scores. Read backgrounds in any order. Once 24 scores are strictly lower, answer yes. Once 8 are at least as high, answer no. Before either condition holds, unseen backgrounds could all lie on either side and change the answer. This is therefore the earliest exact decision in that order given only the outcomes seen so far and no other constraints on the scores. The target request itself always has to be paid for. Partial reading only helps on the first application or when all uses are decided before completing the bank. A complete profile costs exactly 31 reference requests once per distinct question and configuration.

For a target with h strictly lower scores in a bank of size N, suppose the read order is a uniform random permutation. The number of background reads needed for a yes is the position of the kth of h successes. Given h, the h+1 gaps of failures have the same expected size (N−h)/(h+1), so the expected cost is k(N+1)/(h+1). If h is less than k apply the same formula to the (N−k+1)th failure among N−h failures. We report the exact mean over random orders, the measured count in stored order and the worst case, in units of additional requests. These are counts. GPU speed and latency may depend on batching and whether any background work was already completed.

## Smaller banks without relying on a lucky prefix

Draw m references without replacement out of the same N, using a common subset for every score. Use m in 3, 7, 15 and 31 with k=3(m+1)/4. This keeps the same upper-tail fraction. For each target the marginal probability of acceptance is

$$
B(h)=\sum_{j=k}^{\min(m,h)}
\frac{\binom{h}{j}\binom{N-h}{m-j}}{\binom{N}{m}}.
$$

Let p and n be the positive and negative score of a pair. Both use the same question and reference threshold. If p is greater, every threshold accepting n also accepts p. The expected success for this pair is B(h_p)−B(h_n). If p is no larger than n the pair cannot succeed. Take the positive part of the difference and then average. Linearity yields the exact expectation over *all* subsets even when they are shared across recordings. We compare to the first m references in the actual order as a separate sensitivity check. Only the full bank makes a decision about the tested method.

## Transfer of the rule to four literal inputs

Before inspecting [the offset screen](ANCHORS.md), fix one descriptive application to its existing files. Use the first 31 of its 32 training references, with the exact stored four BF16 vectors, ignoring the four offset scalars as in the reader. No reference is selected based on which sounds it contains. The backgrounds differ from those in the test of Frame. The 19 questions come from training and some queried events may appear in the references.

Use Direct for a single pass of four positions, also reporting Rebind with four positions on each of two passes. Compare to the unadjusted decisions on the identical files. This CPU check does not alter the offset or expanded-code studies. Consider another development check of the single-pass rank rule on the remaining 20 earlier groups only if Direct reaches a mean paired rate within five points of the seed-17 uncompressed Matched original on **both** models. Rebind is a diagnostic. A failure stops this four-input rank variant. The 12 earlier groups and these diagnostics can never count as confirmation.
