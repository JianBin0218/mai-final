# Can the very same record support a new kind of answer?

A secondary transfer check, designed while the first encoding job was running. We inspected the distribution and sample text of the human references, and did not inspect any new model outcomes. We keep the primary comparison, the binary read rules and all other endpoints unchanged. The goal is to see whether a question-free acoustic file created for the binary study is useful under a different response format.

## Examples

Each of the 473 test files in [Clotho-AQA](https://zenodo.org/records/6473207) has two questions whose three human responses are not all members of the binary vocabulary. Use both items with all three references, including disagreement and numbers. The [Clotho-AQA license](../../phase2/a-final-v1/LICENSE-Clotho-AQA.txt) covers the questions and references. The earlier project used 257 recordings from this split. No sound or reference-dependent adjustment is permitted. Every file must have exactly the same archive digest as the binary run.

## Generation

Use the native pretrained causal decoder with no list of candidate answers. Append a fixed instruction requesting a single English word or number. Generate greedily over the full vocabulary until native termination or eight generated tokens. Retain the complete strings, token IDs and stopping indicators. No parser uses a question or a reference to choose a substring. Every question is answered independently. We reuse the generation convention of the earlier answer-format experiment. We ask for the answer to each human-authored question.

Use Direct for this open-response check on both backbones. It is the standard pretrained decoder taking the restored acoustic features. The learned writers only experienced binary training. Also report Rebind with its current open question, including six fits. This lets us reconstruct how the original full-size fixed binary policy fares when asked for words. Do not choose between them on these results. Compare to:

* Full original audio and text alone, using the same prompt.
* Uncompressed Matched written for each of the four original binary questions and read with either open question. Use every seed and average within file. Also give a raw rewrite with the current open stem.
* The very same Direct read on another recording's four-bit file. Use the fixed duration-matched swaps from the binary study. Also exchange for Rebind.

Full-audio, text and original-writer baselines run in a separate process. The new archive reads are prohibited from accessing recordings and from modifying the bytes.

## Scoring

Require the entire normalized generation to equal an individual normalized human answer. Use Unicode NFKC and case folding, punctuation as word boundaries, collapse whitespace, and map single English number words from zero to twenty to digits. Preserve articles, stop words and plurals. An empty answer always misses. The main score matches any of the three annotators. Also score the mean fraction of agreeing annotators, exact stripped case-insensitive string match, agreement with the full-audio generation and frequency of emitting yes or no. No semantic judge or additional retrieval is used. These scores are distinct from a fixed-vocabulary classifier or full dialogue quality.

For the same 198 unique-uploader recordings and 99 duration-matched pairs as the binary study, require Direct to exceed Matched, text and exchange on any-reference match, while keeping the change from full audio at least −5 percentage points. Apply the lower endpoint of a two-sided 95% percentile interval to each difference and require all four conditions in both models. Use 20,000 paired draws of intact swap pairs and repeat with independent seed resampling. Report both read rules. On all 946 items and on files outside the prior 257, report results with uploader resampling, including full, text and Matched. Report separate accuracy on questions with an unambiguous majority and on unanimous questions. The unit for these subsets is an eligible question, with uploader clusters kept intact. Give exact question and file counts.

A useful score on this check supports short-answer reuse in the evaluated setting. A text-only model can exploit word priors. Similar recordings can have the same true answer, so exchanged records can legitimately be correct. Correctness of the old binary response is evaluated in its own study and is not assumed here.
