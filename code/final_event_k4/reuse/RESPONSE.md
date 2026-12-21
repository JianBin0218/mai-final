# Can four inputs reproduce how the writer reacts to a question?

This is one last, narrow development test of the assumption behind [delaying the question](PROTOCOL.md). The equal-byte comparison is complete. Compressing the inputs at each pass is a separate, stricter problem. The [previous screen](WINDOWS.md) stopped on the first twelve earlier quartets. Qwen2-Audio was 11.46 points short even at its best inspected checkpoint. We do not extend that fitting procedure.

## Motivation

When a question changes, a specialist writer should change its judgment. Matching the full hidden states on a generic question gives common features considerable influence. The writer can match those and still make roughly the same decision on many questions. We will instead fit the variation across questions on **one** recording, including the final two-choice distribution after the actual writer and reader. The hypotheses, prompts, method and gate below precede these fits. They were informed by all earlier four-position screens. This pilot cannot establish generalization.

## Fixed probes at writing

The fixed 32 English prompts ask about acoustic properties, timing, texture or broad categories. They are hand written and shared by all recordings. The source contains the complete list. We check exact disjointness from evaluation questions. Related concepts are allowed and overlap in meaning is possible. No finite event inventory, downstream prompt, training label, answer key, other recording, generated text or surrogate assigned label is supplied to the optimizer. On the input recording, use the full features with the frozen seed-17 Matched writer and the original frozen four-input reader as the teacher. Each probe is asked separately with both option orders. A positive teacher margin means yes.

## Fitting

Start at four temporal means. Run the first 12 Adam updates of the earlier 40-update generic state-matching procedure, using its exact schedule. Starting from that checkpoint, use a new optimizer for 48 updates in six cycles. Each cycle covers all 32 questions once. Sort by the teacher's average margin across option orders. Each four-question batch includes one random permutation element from each of the four ordered bands, shuffled independently with the same seed schedule for every recording.

Minimize three terms on each batch. Take the last four learned query positions at the same depths as the earlier state fit. Normalize each state to unit RMS. For each question form the student minus teacher difference divided componentwise by the square root of one plus one quarter the teacher's absolute value. Add the mean squared residual and twice the mean squared residual after subtracting its mean over the four questions at the same coordinate. The latter equals half the mean squared discrepancy in changes over all ordered pairs of questions, including the diagonal. It vanishes for a common residual.

Also use the **actual** scaled and shifted states at the last depth in the two reader calls. With signed margins divided by four, add 0.1 times the mean Bernoulli KL divergence from teacher to student over both option orders. Gradients pass through both frozen model calls to the four input vectors alone. Use Adam with betas (0.9, 0.98), epsilon 1e−9, initial step 0.018 times the warm-start RMS of the recording, and cosine decay to 12% of the starting rate. Round the student inputs to BF16 in every forward. Save the warm start and the 24- and 48-step snapshots. Remeasure the same full-probe objective at all three snapshots.

At access one file contains exactly four BF16 vectors, with no header or offsets. Rebind takes four acoustic positions in the writer followed by four in the reader. Direct takes four in the reader alone. Use ordinary dense positions. Discard teacher, original features, probe answers and fit traces before scoring. The byte and position budgets match this strict objective. Fitting time at ingestion is a major additional cost.

## One possible continuation

The only advance rule uses final-step Rebind, first on Qwen, where the other screens fell short. Report raw and leave-one-quartet-out order-specific median adjustments for all steps, including Direct. The read adjustment with the higher final Rebind paired rate is eligible, with ties going to raw. Require it to be within five points of its seed-17 Matched reference **and** strictly better than its own warm-start Rebind under that adjustment. Use exact counts for the decision. If Qwen fails, stop. If it passes, apply the same rule on MiDashengLM. If both clear it, freeze their choices and offsets from the twelve earlier quartets and check the remaining twenty earlier development groups. That check would still concern earlier data. None of these screens may change the main evaluation or use either additional cohort.
