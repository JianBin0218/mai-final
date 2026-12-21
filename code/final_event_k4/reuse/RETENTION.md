# Choosing a byte budget with the answer orientation hidden

This is an additional design developed after examining the old FSD50K pilot, while encoding the primary test, before opening any fresh predictions. It leaves every earlier choice and criterion intact. It makes an existing sufficient condition operational. The proof, the selection program and the read benchmark will be pinned before the held-out outputs are opened. All comparisons here are secondary.

## Observations

In a crossed quartet, hold the identities of both target prompts and both values of the other source fixed. For one target slot, the correct binary table of source versus target is a permutation matrix. The same permutation applies across both values of the other source, layouts and training seeds. The selector receives only original-question decisions, a pairing of recordings and questions and the structural fact that there is one positive in each row and column. It does not receive an orientation, a recording, a question string, a candidate label or a decision on a redirected trial. This setting assumes access to controlled complementary examples. Constructing the clips and training the original writers used labels. The choice of candidate family was informed by earlier results.

Let M_s(a,h) denote the fraction of paired original trials solved by system a on slot s if the unknown permutation is h. Average over both targets, both values of the other source, both layouts and all fits within this slot. The old system is b. Only two assignments are possible per slot. The sharp worst-case loss given the specified information is

U(a) = average over slots s of max over the two h of [M_s(b,h) − M_s(a,h)].

The actual loss on this set is at most U(a). For sharpness choose a maximizing h for each slot. These choices are jointly feasible when the orientations are hidden independently across slots. The guarantee is conditional on this design and on the measured set. Given names or links across groups one might be able to impose further constraints. For any orientation a lost pair requires two different baseline answers and at least one changed decision. This proves U(a) ≤ d(a) for the earlier change bound. For a current-question-only rule the gain over the old redirected rate is at least M_old − U(a) − C_old when the old matched rate is known on the same data. The bound on the original loss by itself needs no such input. An observed upper bound on the old data makes no promise on future data.

## Rule

Use the same 32 earlier FSD development quartets (sequential) and six fitted writers. Compute the candidate decisions in a single runtime with the actual two-byte footer. Use the archived uncompressed Matched diagonal of the development run as reference. The new readers match the rates comparison in COMPARISONS.md. Use only the current-question read from signed four-bit frame records with divisors 1, 2, 4, and 8 of the 8D archive. Try Direct and Rebind without offsets at every rate. For every candidate, compute U in exact paired-trial counts, averaging over the two alternative nuisance sources, two target prompts, two layouts and six paired seeds before maximizing over orientation. A deterministic decision is repeated for comparisons with each old seed.

Keep candidates with a sample upper bound of at most five percentage points. Choose the fewest persistent bytes. If both reads qualify, prefer Direct for its single model pass. If no candidate qualifies, abstain. No threshold sweep. For context also report the looser d using the same cutoff, the rate selected by simply requiring 95 percent single-answer agreement on the diagonal, and descriptive comparison to a selector given the actual original accuracy loss. No requirement to equal the earlier policy.

## Held-out check

Freeze selected candidates before inspecting the primary test. Test the recommendations on all 80 primary source groups in the sequential condition, using archived predictions without rerouting. Compare to Matched under exactly the same three primary inequalities with the same grouped percentile draws, followed by the crossed-seed sensitivity. Show the measured U and actual loss on the fresh set, and the rate of single-answer changes. Keep all rates and both reads in the results. Verify the inequality and invariance to reordering separately. Re-evaluating U on test responses is an audit and never changes the selected rate. Use the proof only for complete complementary grids. There is no analogous assumption of two possible orientations for arbitrary questions.
