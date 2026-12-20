# Could the choice of mixing ratio hide a better tradeoff?

Secondary analysis specified during the first backbone load on 21 December 2026 in Taipei. No scores of a newly trained writer or a new quartet were available. Keep the [development selection](mix_protocol.md) and every primary decision unchanged.

## A check across the full grid

A failed development choice does not rule out another ratio. Ask how high a fixed early recipe in the seven-point grid can score on follow-ups if it keeps M within five points of Matched+. Also allow convex combinations of the paired rates. This relaxation includes a lottery over training recipes chosen once for the entire paired evaluation. It does not describe changing policies between the two recordings, routing on item content, jointly reading multiple records or training a new architecture.

For recipe k, let A_k = M_k − M_0 + 0.05 where 0 denotes Matched+. For any mixture with weights w, nonnegative slack requires the weighted mean of A to be nonnegative. For every λ ≥ 0,

> sum(w_k P_k) ≤ sum(w_k (P_k + λ A_k)) ≤ max_k (P_k + λ A_k).

Pick λ once per reader on the 32 development quartets with seed 17. Minimize the last maximum over λ ≥ 0, breaking ties by smaller λ. Check zero and every nonnegative crossing of two lines. Use rational rates to choose the crossing. Freeze the number before evaluation. The inequality remains valid for any chosen nonnegative λ even if the development tradeoff fails to transfer.

On the 48 new quartets and five nonpilot fits, estimate L_k = P_Fixed − P_k − λ A_k. Share resampled quartets across all methods and fit indices between k and the zero endpoint. Use independent fit indices for Fixed. Also give quartet-only estimates. As a secondary check, ask whether the minimum lower endpoint exceeds zero or five points on both sampling schemes. If so, every such retained early policy falls short of Fixed by the specified margin under this uncertainty analysis. The same logic applies to both readers jointly only if each passes. This compares P at a reference retention constraint. Always show Fixed's own retention test separately. An inconclusive inequality says nothing about feasibility.

This is an intersection of directional tests for a single fixed λ. The smallest of the pointwise lower limits is a lower limit for the minimum, up to the calibration of the marginal intervals. To see this, fix a true minimizing index. If the smallest lower limit exceeds the true minimum, its limit at that index does too. We make no simultaneous coverage claim for the whole vector. There are only five held-out fits. The bootstrap cannot represent training failures absent from the sample.

Separately show the descriptive best feasible convex combination of the observed test points as a diagnostic of tightness. Check all feasible vertices and line segments crossing zero slack. Verify weak duality against the development penalty. Never treat this test optimum as a selected system.
