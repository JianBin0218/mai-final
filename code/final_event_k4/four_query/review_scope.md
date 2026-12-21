# Limits of recovering an answer by changing the earlier question

This is a secondary analysis of the responses in the [follow-up design](review_protocol.md) and [additional natural comparison](review_reference.md). We fixed it after observing the original studies, the discovery decomposition and the first development score for the new Matched writer. We have seen no new evaluation scores. It adds no fits, changes no selection or primary decision, and is intended to clarify the interpretation of the same cue intervention.

## What can changing the earlier question recover?

Let h(i,w) indicate whether answer i of a required pair is correct using earlier cue w. Let e be the average over the two w of h(1,w) h(2,w). Let t be success on the same pair with the appropriate current cue for each read. Compute

    a = max_w h(1,w) × max_w h(2,w)
    t − e = (t − a) + (a − e).

The maxima may use different earlier cues and depend on the correct answers. This gives an upper bound for any rule limited to choosing between these two already observed binary answers separately for each request. It is an outcome-informed diagnostic, never a deployable system, an accuracy ceiling on different readers or an upper bound on what the vectors encode. If the mean of t − a is positive, even this oracle falls short. Report t − a, a − e and the separate probabilities of winning and losing to a. The latter allow inspection even when means cancel. Within I the oracle has no advantage over e. Test these identities by enumeration.

## Same algebra on a different task

For all 100 balanced natural recordings, take every positive / negative target pair. Its two remaining questions are possible earlier cues with opposite majority answers. Use the identical E, B, I partition from the plan, but now there is one 2 × 2 grid per pair and layout (one file, two target questions). A pair lies in E if that grid is F or R and in I if both target answers are invariant to the earlier question. The current term t uses a separate diagonal write for each question. Check that the net change recovers the original M minus P in this evaluation. The controlled experiment asks one question across two files. Their percentages must remain separate.

Report per method and backbone for the original six Matched fits, the ten fresh Matched fits, and the equal-exposure and development-selected Matched fits, using the original 50 exchange groups and the independent-fit study draws. For this within-writer comparison always resample both cue assignments with the same fit. Do not use the 20-file stress sample for this extension since its remaining questions have the same majority answer. Treat all these as secondary, pointwise estimates. Do not claim that invariance of the answers to the two observed alternatives proves a mechanism or invariance to all questions.
