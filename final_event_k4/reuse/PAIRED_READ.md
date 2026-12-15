# Can the loss used for reading help a literal four-position record?

This is a CPU-only development extension of the [fixed offsets](ANCHORS.md) after their unsuccessful screen. We use exactly the archived BF16 files from that screen and the old 12 groups. Its results and decisions stand. The [independent acquisition](FOLLOWUP.md) uses different files and plays no part here.

The best common cutoff on those earlier four-vector scores was too weak. A question can shift both layout scores and a recording can change one reader's offset more than the other's. We ask whether the learning objective should charge for the more difficult side of a substitution pair. This requires labeled calibration examples. At application each file still has to be read on its own with the current question, without the paired file.

## A prediction per file

Keep the same seed 17 and evaluate both option orders independently. Each model receives its own learned coefficients, shared over prompts and recordings. Direct consumes four restored positions. Rebind consumes the same four in the writer, then four in the reader. Combining them costs all three passes. There is no fusion across layouts. For each of these two pathways and the current layout export

1. The target's yes-minus-no score and its mean of the two option logits.
2. The median margin already encoded among the four offset scalars in the record.
3. The median, lower and upper quartile of the margin for the question on the 32 fixed four-position records from training, and the mean of their two-option mean logits.

Use linear interpolation for quantiles. Center and scale each scalar separately within each layout on training groups only. A zero-variance column has scale one. Append a constant and a signed layout indicator. Include one vote per file, question and layout. For a first encounter with a prompt, computing both pathways on the 32 references is a real extra cost. The global bank and earlier cost of producing each file are unchanged.

## Compare losses using the same held groups

For each training substitution define `a = -s(positive)` and `b = s(negative)`, where s is a linear combination of the above features. The joint loss is `log(1 + exp(a) + exp(b))`. A missed pair has at least one nonnegative argument, so its indicator is bounded above by this loss divided by log 2. This is a smooth approximation of the larger of the two errors and zero. Its two gradient weights sum to less than one and favor the harder member. It is a convex surrogate with no claim of optimal paired accuracy. The separate loss is `log(1 + exp(a)) + log(1 + exp(b))`. It counts both errors and gives the same per-example weights as ordinary binary logistic regression. The two losses coincide up to a log correction from the missing `exp(a + b)` term.

Minimize the mean over training pairs plus 0.01 times the squared coefficient norm for either fit, including the two final coefficients in the penalty. Fit by Newton iteration with backtracking. The regularizer makes the objective strictly convex. Check the gradient independently and require residual convergence. Answer yes for positive scores, no for negative scores, and A at exact equality. Exclude one entire quartet at a time, including the other layout, before computing training statistics. Keep both separate and joint fits with Direct alone, Rebind alone and both, plus a combined joint fit without recording or question offsets.

## Stopping

Only the joint loss with both pathways and the full set of inputs can advance. Require the leave-one-quartet-out paired rate on these 12 earlier groups to come within five percentage points of the original seed-17 uncompressed Matched read in **both** models. This is a development screen subject to prior inspection of other methods. On failure stop. Other rows are ablations. On success freeze both fits trained on all 12, then check the remaining 20 earlier development groups before any extension. There is no change to any previous interpretation or procedure.
