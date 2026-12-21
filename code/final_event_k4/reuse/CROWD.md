# Human questions on natural recordings

This is an additional external check, planned after the primary study started and before inspecting any test outcomes for delayed binding. It leaves the new-source study, its acceptance criteria, model choices and storage budgets unchanged.

## Scope

Use the official Clotho-AQA test CSV and all four yes/no questions per recording. Choose the majority of three votes for each question. Keep every original question, including ambiguity, grammar and negation. Append only the two experimental A/B layouts. The common preprocessing supplies the waveform to the frozen model. Use the primary Matched writers with all six seeds, and the read rule already locked for each backbone. Report both Rebind and Direct without adaptation. No Clotho training is used in this system. The earlier A-line used 257 official test recordings with a different system and question selection. Report that overlap, and state the results separately on recordings outside that manifest. These checks cannot exclude foundation-model exposure.

For the main comparison here, restrict to the 248 files with two yes and two no majority votes. Take one per distinct case-folded uploader in the provided manufacturer field by minimum SHA-256 of UTF-8 "reuse-20261214|" followed by the filename. This gives 198 recordings. Order them by duration with the same hash to break ties, pair adjacent files, and use both directions of the swap. The 99 recording pairs are disjoint. Keep records with no source URL and report their count. Check exact decoded PCM uniqueness. Neither filtering nor pairing uses model outputs.

## Unit of success

Choose one of the four asked questions as the initial question. Among the other three, choose one positive and one negative question. Evaluate both on the same stored memory, in separate calls with a fixed option layout. Average over all eight such triples, both layouts and the fixed seeds within a recording. Each initial question has two equally weighted choices. Each follow-up question occurs with both initial truth values in the design. This scoring prevents a rule that only copies or reverses the initial truth from passing a pair. Original-question accuracy for a pair uses each question's own initial write. A representation independent of the initial question has identical paired accuracy for those two conditions by construction.

For the policy fixed on old FSD recordings, report the change in both-correct accuracy versus Matched for the new pair and the original pair. Also compare new-pair success with the same read rule applied to the other file's bytes and with the language model given just the questions. In the swap, the target prompts stay fixed. Apply the same question format to all methods. A positive grounded transfer finding on this subset requires all five one-sided comparisons below in each model, using lower endpoints of two-sided 95% intervals.

* New-pair gain above zero over Matched
* Original-pair change at least −5 percentage points
* New-question single accuracy above 50%
* New-pair gain above zero over the text-only reader
* New-pair gain above zero over the exchanged record

Use 20,000 paired percentile replicates over the 99 intact swap pairs, with a second analysis crossing that bootstrap with seed resampling. Use the primary study's bootstrap streams. No pooled success over models. These are descriptive secondary gates, separate from the primary one. Human questions can be related or refer to different acoustic properties. A swap changes every sound. This check does not establish complementary labels on another waveform, support for anaphora, conversation, or open-generation quality.

## Coverage and sensitivity

Also report the results without the swap on all 248 balanced recordings, all balanced recordings outside the earlier 257, all balanced files in which all four answers are unanimous across annotators, and all records in the selected 198 outside the previous 257. Show unweighted single-question accuracy on all 473 files (1,892 binary questions), both as an original question and after each of the three other possible initial questions. Use uploader-cluster resampling for the unpaired coverage checks with all recordings receiving equal weight in the point estimates. Show the nominal yes frequency. Report the original model reader on full audio, uncompressed current-question rewrites, both four-bit rules, the matched initial-question write and the text-only baseline. No new per-item gate or selection follows from this check.

## Sources

The dataset is by Tampere University. The [official release](https://zenodo.org/records/6473207) lists checksums, collection details and audio licenses. Text and votes are covered by the [project's copy of the Clotho-AQA license](../../phase2/a-final-v1/LICENSE-Clotho-AQA.txt). Audio files remain in the local cache.
