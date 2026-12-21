# Which extra count can certify that changing the writing question helps?

Supplement fixed on 21 December 2026, Taipei, during model initialization. This development follows the independent review of the 40-quartet results. The primary mixed-writer study in [the experimental plan](mix_protocol.md) is unchanged. No new test predictions have been seen.

## A certificate from one extra rate

Hold the target question, the two recordings, the model and the layout fixed. Let I indicate an unchanged target response under two earlier cues on each recording. Write t for success on both recordings with the target cue and e for average paired success with the two earlier cues. Thus M = E[t], P = E[e], J = E[(t−e)I]. On I, e is binary. Add D = Pr(I and e = 0). It counts failed pairs with invariant earlier answers as a fraction of **all** trials. It can be recorded before observing any target-cue outputs.

For arbitrary mixtures of deterministic binary responses as in the earlier Appendix B, a feasible tuple obeys 0 ≤ M ≤ 1, P,D ≥ 0 and P + D + |S| ≤ 1. The sharp identification interval given M, P, S, D is

> max(−P, M + D − 1) ≤ J ≤ min(D, M, 1 + M − 2P − D).

A strictly positive J is therefore guaranteed exactly when D > 1 − M. The equivalence concerns what these summaries establish. Failure of the certificate leaves the possibility of positive actual recovery open whenever the upper endpoint is positive. Point estimates and resampling uncertainty are separate questions.

To see necessity, let q = Pr(I and e = 1) and h = q + D. Giving every invariant failure full credit cannot violate the directional bound because both recordings must lie outside the two complete directional patterns. Thus P + D + |S| ≤ 1. Off I at least one recording changes its answer, so e ≤ 1/2 there. Consequently max(0,2P + D − 1) ≤ q ≤ P. The successful target-cue mass inside I is q + J. Intersection bounds for M and h give max(−q, M + D − 1) ≤ J ≤ min(D,M − q). Eliminating q gives the displayed interval.

For sufficiency take q = max(0,2P + D − 1,−J). Put masses D and q on invariant failures and successes respectively using constant answers and perfect answers. Put 2(P − q) on one perfect and one directional grid and 1 − D + q − 2P on two identical directional grids. These two types have e equal to 1/2 and 0 respectively and never belong to I. Their signs can realize any S with |S| ≤ 1 − P − D. Allocate current success q + J within I and M − q − J outside I. All capacities follow from the displayed inequalities. This construction works for either target slot. Projecting away D recovers the original three-summary theorem.

The reviewer supplied a counterexample with identical M,P,S, directional frequencies, row ceiling, and the three failure rates. The two systems have D = 1 and D = 0. The verification program checks this example, all deterministic responses and the extreme points of the five-dimensional region using rational arithmetic.

## Empirical use

On the earlier 40 and the new 48 quartets separately, show D, the resulting interval, the narrower interval if q is also known, and the observed J for the two Cued readers. Report pointwise 95% crossed intervals for the signed certificate margin M + D − 1. Show a diagnostic conditioning on target name by applying the bounds separately within names and averaging with the observed name frequencies. Use the intersection bounds with q observed for that diagnostic, since a name-specific target alone lacks the full two-column design for S. These are finite-sample summaries. Do not assume the partition certifies a population result. The direct primary estimates and decisions are unaffected.
