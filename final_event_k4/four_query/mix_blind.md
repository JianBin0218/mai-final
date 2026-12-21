# Can the same language-model writer work without a question?

**Secondary control, 21 December 2026 in Taipei.** We specified this comparison after seeing the seven development points for each model and the training traces of the five additional Qwen fits per fraction. No predictions for the 48 new quartets have been computed. The [main study](mix_protocol.md), [development refinement](mix_between.md) and [bound on the original seven recipes](mix_frontier.md) remain unchanged. The earlier Blind writer used 192 mixtures and batches of four questions. It cannot isolate the effect of omitting the writing prompt at the expanded budget.

## A single change at two stages

Consider the same language-model writer, decoder, token positions at readout and per-request budget as Matched+. Each writer stores four BF16 vectors and each request receives only those vectors and the current prompt. Dropping the writing question uses the existing audio-only template with no text segment. It changes the length and positions within the writing pass. The reader still sees the same four consecutive acoustic positions.

| Arm | During fitting | During ingestion |
|---|---|---|
| Matched+ | Read question | Original or other-slot question |
| Omit | Read question, reuse Matched+ weights | No question |
| Blind+ | No question | No question |

Omit changes the writing input with the parameters held fixed. Blind+ trains the model to write under this same omission. That contrast keeps the inference problem fixed and changes how the weights were learned. Both new conditions have M = P by construction. This equality alone establishes no accuracy gain. Fixed also has M = P but differs in architecture, positions, attention and optimization.

## Budget and evaluation

Train Blind+ once per original model and seed from the exact Matched+ starting tensors. Preserve the frozen encoder outputs on all 1,344 training recordings, 10,752 read labels in the original order, answer layouts, batches of 24, 448 updates, optimizer, learning rate and clipping. Omit only the writing stem on every update. No tuning, early stopping or development selection. Retain all fits. Apply the same single-device lock and separate write and read processes as in the main experiment. Verify acoustic feature hashes against the original evaluation on all 192 controlled files. Require one stored record per file, model, arm and fit.

Use the same 48 quartets. Exclude seed 17 for comparability with the primary analysis. Also report all six fits, the first 32 groups and equal target-name weights separately. Report paired M and P and follow-up single accuracy, including individual fit rates. Use the same 20,000 quartet-only and crossed bootstrap draws and 95% pointwise intervals. Pair fits for contrasts within this writer architecture. Independently draw fits for contrasts with Fixed.

1. Measure Omit minus Matched+ and Blind+ minus Matched+. Report the same three criteria as for mixed training. Both resampling schemes must put the lower limits for ΔM at or above −5 points, ΔP above zero and single follow-up accuracy above 50%.
2. Measure Blind+ minus Omit. Ask whether removing the question during fitting improves paired accuracy when the question is absent at ingestion. Require positive lower limits under both schemes. The same contrast applies to M and P.
3. Compare Blind+ with the primary development choice and with Fixed. To match Fixed while retaining original accuracy, require both lower limits on Blind+ minus Fixed P at or above −5 points as well as retention against Matched+. Report Fixed's own retention separately in the main study.

Any two-reader statement requires both readers. These are secondary diagnostics with no correction across questions. No test-driven selection between systems, no claim about deleting text while holding the writer's internal positions constant and no extrapolation to the natural tasks.
