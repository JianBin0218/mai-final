# Does the short-answer result depend on which reference counts?

This is a sensitivity analysis after the [328-question outcome](reply_decision.json) and the [error partition](word_agreement.json) were known. It uses only those outputs. The primary result, the three submitted answers per prompt, string normalization, reader, data, and checks stay unchanged. This analysis has no role in method or threshold selection.

Some prompts have three different answers. Matching any one is the original criterion. What happens when the evaluator accepts just one? Use the same chosen answer for the two models, every system, every initial question, all writer fits, and every appearance of a prompt in the bootstrap. Keys may vary across prompts. Distinct spellings that coincide after the original normalization represent one answer.

## Four readings of the same data

1. Reproduce the original any-reference comparison.
2. Use the expected score of a uniform draw of one of the three annotator responses, keeping repeats. This is the previously recorded vote score. Take the expectation before resampling.
3. Require the majority answer wherever at least two references agree. For a three-way tie allow any of the three. Evaluate sensitivity to every way of breaking all ties.
4. Allow any single submitted response for each prompt, even a minority response. This is a worst-case stress test. It does not estimate how an annotator would actually behave.

Report all four original differences for Adaptive in the combined sample on each model. These compare to Matched, text, swapped Adaptive and uncompressed audio. Also check the two direct comparisons with Frame and Opus separately, with no role in the original decision. Reuse the existing 20,000 draws over 82 pairs and the crossed draws over writer fits. For a sensitivity claim keep the original strict lower limits of zero for the first three contrasts and the inclusive −5 percentage points for the last. These are checks on the same recordings under alternate scoring conventions.

## What is exact

For a given contrast and one allowed reference, the contribution of a prompt is the difference of match indicators averaged over all initial writes and fits. Minimize this difference separately at each prompt. With nonnegative weights on recording pairs, the resulting single fixed key is worst for the mean and for **every** group resample. The same reasoning gives the upper extreme. Quantiles preserve the ordering. The extrema are attainable for each contrast. A guarantee for all contrasts holds when each passes for all keys, even when the maximizing or minimizing keys differ across contrasts.

The crossed resampling can change the fit weights. For the lower bound minimize each prompt separately for each distinct vector of fit multiplicities, then take the lower endpoint. This covers every fixed allowed key but may be conservative. Also give the endpoint for the single fixed key minimizing the original mean. It is a failure witness when it misses the margin. If the two disagree on a decision, report it as undetermined. For contrasts with no fit-sensitive system, the two calculations must agree.

A chosen key concerns the given three references only. It says nothing about missing synonyms, spelling variants, or broader semantic equivalence.
