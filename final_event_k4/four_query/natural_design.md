# Can four vectors retain the reader's response to a change of recording?

## Scope and chronology

This follow-up starts after the independent review of the four-vector paper. The reviewed [paper](../paper/four/report.pdf) uses an earlier retrospective set of 80 natural recordings. For this follow-up those 80 are development data. The underlying [human questions](https://zenodo.org/records/6473207) belong to Clotho-AQA. We use the whole-recording binary task from the earlier natural analysis. A positive and a negative question about the same recording must both be right in the same option order. We never give the system a list of questions at ingestion or at retrieval.

The data split and exchanges below precede any model evaluation on the 100 target recordings. Metadata, answer balance, question text, durations, file checksums and decoded waveform fingerprints were used to assemble and audit the split. This is an internal prospective holdout on public annotations. It is neither an official leaderboard test nor evidence of disjoint pretraining data. Development and a separate decision to lock models must precede target inference.

## Sampling

- [Selection code](natural_sources.py), [manifest](evidence/natural/sources.json), [waveform fingerprints and exchange map](evidence/natural/audio.json), [training-only projection](evidence/natural/support.json).
- Require an identifiable recording, an uploader, and four binary questions with three yes/no votes each. Use majority answers. For targets require exactly two positives. Search train and validation, never the official test split.
- Exclude earlier Clotho filenames, known source IDs, uploaders of the preceding human studies and identified training and initial FSD development sources. Check all 6,620 prior native PCM fingerprints. The old administrative reservation of the entire validation list is lifted for items with no actual usage. Earlier usage beyond these checks, including unidentifiable aliases, cannot be ruled out.
- Among 112 eligible recordings and 101 uploaders, traverse ascending SHA-256 of "natural-four-20261219|" followed by the filename, take one per uploader, and omit the last to keep whole exchange pairs. This leaves 80 train and 20 validation recordings. All 400 questions remain. There are 377 distinct verbatim stems.
- For 24 of these uploaders another recording appears in another FSD assessment. For 35 another recording appears in an older Clotho inventory. Their union has 51 uploaders. Report the other 49 as a restricted sensitivity analysis. Of these, 48 form 24 complete exchange pairs. Report those 48 for the stricter exchanged-audio check.
- In each split, maximize the number of exchanges within these two uploader strata, then minimize the sum of absolute duration differences. Match adjacent sorted durations within each stratum after optimizing the two singletons. A preliminary concatenation of strata introduced a 14.25 s boundary mismatch. That pairing was replaced before target inference. Final target gaps average 0.276 s and range up to 1.281 s. Selection and all waveforms are unchanged.
- Training uses 472 official train recordings from 472 distinct uploaders disjoint from development and targets. Older recordings are permitted here. No training, development or target recording or identified uploader crosses between these three splits. Training and targets share 62 exact stems, accounting for 82 target questions. Including development, 89 target questions have an exact match. The test concerns new recordings, not new language.
- Inference is separate by model. Use recording exchange pairs as resampling units, keeping questions, layouts and contrasts paired. Resample all six paired fits together as a second dimension. A fixed comparator has one column and broadcasts across fits. The decision uses pointwise 95% paired bootstrap intervals, not question counts treated as independent trials.

## Development question

On the 80 previous recordings, Wide detects fewer positives than the full recording in both readers. Changing the global yes threshold leaves a gap on at least one reader. A one-fit exploratory screen on these 80 examines simple changes to the existing weights, slot dispersion and position spacing. It cannot establish why a positive was missed.

The main experimental idea is to train a question-independent writer to preserve how the frozen reader's answer changes when only the recording changes. Use the training-only projection, which supplies stems and waveforms without answer votes. Each training stem is asked of both its own and its duration-matched exchange recording. Do not assign a ground-truth answer to the exchanged recording.

For a given stem and layout let the two full-audio yes-minus-no logit margins be $t_1,t_2$, the four-vector margins $s_1,s_2$, and $e_i=s_i-t_i$. Compare two losses on exactly these same teacher and student requests.

$$
L_\lambda = ((e_1-e_2)/2)^2 + \lambda\,((e_1+e_2)/2)^2.
$$

With $\lambda=1$ this is ordinary mean squared error on the two individual margins. With $\lambda=1/4$ it puts four times as much weight on preserving the recording difference as on preserving the common component. A shared additive question bias cancels in the difference. A nonlinear interaction with the question need not cancel. This is a behavioral target of a frozen model and an exchange is not guaranteed to reverse the truth.

Both fits start at the same Wide writer and use the same data order, layouts and optimization schedule. Only the writer's four linear scorers, gains and offsets may change. Keep the 32/28 KiB record, one frozen reader call, four acoustic vectors and the common timing convention. No prompt, teacher result or adaptation state travels with a recording. Training requires extra full-audio calls and is accounted for separately.

Development is exploratory. Do not call one positive pilot a replication. Select a common training horizon for the two objectives per reader on development, report both and use a separate dated lock to define the candidate and comparisons before running any target example. Include the earlier Wide, an untrained quarter prior, the original question-bound writer, text-only, exchanged audio and the full recording. Calibration must be estimated on development only. A claim specific to difference weighting requires a paired gain over ordinary distillation on the same training data.
