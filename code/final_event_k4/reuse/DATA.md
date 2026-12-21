# Reading the evidence

The [paper and poster](https://github.com/JianBin0218/mai-final/blob/1fc8c796fedbadca089951f61eb511815012f3fd/final_event_k4/paper/reuse/README.md) use the original training-assignment study and a second evaluation on different sources. The [first study's data dictionary](../coupling/DATA.md) describes its training histories, held-out decisions and intervention archives. This page describes the second study.

## Start with an estimate

[estimates.csv](estimates.csv) is a long table with one row per estimate. Select `model=qwen` or `model=dasheng`, `study=main`, `condition=familiar_seq`, `kind=contrasts`, `method=rebind-matched` or `method=direct-matched` respectively. Use `measurement=redirect_pair` for the gain on new questions and `match_pair` for the change on originals. The `summary` row for the corresponding reader with `measurement=redirect` gives the third quantity that enters the primary decision. The [decision file](decisions.json) checks the joint criteria before rounding. The [index receipt](scorecard.json) counts the estimates by analysis.

| Field | Meaning |
|---|---|
| `model` | One frozen backbone. MERaLiON and Voxtral have separate three-writer comparisons only. |
| `study`, `condition` | Analysis and cohort or subset within it. Different samples and endpoints should stay separate. |
| `kind`, `method`, `measurement` | An absolute estimate, paired difference or check and its path in the source report. A difference is first minus second. |
| `estimate` | Rate in percent, change in percentage points, or 100 times a signed score. |
| `group_low`, `group_high` | Paired percentile endpoints from resampling complete groups. Endpoints for repeated measures are computed on the difference in each draw. |
| `crossed_low`, `crossed_high` | A sensitivity check that also resamples fitted writers when relevant. |
| `n_fits`, `value_1` through `value_6` | One deterministic estimate, or the paired estimates in training-seed order 17, 23, 41, 53, 67, 79. Shorter lists use the corresponding prefix. |

For a minimal CPU query in `code/` use the following script with a standard Python interpreter.

```sh
taskset -c 0-3 python3 - <<'PY'
from pathlib import Path
import csv
path=Path("final_event_k4/reuse/estimates.csv")
wanted={"qwen":"rebind-matched","dasheng":"direct-matched"}
with path.open(newline="") as f:
    for r in csv.DictReader(f):
        if (r["study"]=="main" and r["condition"]=="familiar_seq" and
            r["kind"]=="contrasts" and wanted.get(r["model"])==r["method"] and
            r["measurement"] in {"redirect_pair","match_pair"}):
            print(r["model"], r["measurement"],*(round(float(r[x]),2)
                  for x in ["estimate","group_low","group_high"]))
PY
```

## From a recording to scores

[rendered.json](rendered.json) maps each group to the recordings, ordered question strings, answers, waveform digests and original sources. [sources.json](sources.json), [triads.json](triads.json), [pcm.json](pcm.json) and [exclusions.json](exclusions.json) document source selection. The [allocation rules](SOURCES.md) and [input verifier](recordings.py) specify the audio checks.

- `familiar_seq` and `familiar_overlap` use the same 80 sets of four source clips, with different timing. `unseen_seq` and `unseen_overlap` similarly use another 64 sets. There are eight files in each source group, alternating sequential and overlapping conditions. Taking every second item starting at zero yields the sequential quartet.
- The four questions are ordered by two source choices for slot 1 followed by two for slot 2. The four truth rows are `1010`, `1001`, `0110` and `0101`. For target question 1, compare rows 1 and 3, then 2 and 4. For target question 3, compare rows 1 and 2, then 3 and 4. The opposite question in each slot uses these same pairs with reversed truths.
- `home_raw` uses 48 DESED triads, three unmodified recordings per group. Their truth matrices are three-by-three identity matrices over the three designated event questions. They do not have a four-cell signed statistic.

Under each model directory, `encode` holds results that depend on the raw sound. `decode` holds replies recovered from bytes. Their `complete.json` files contain the SHA-256 hashes for the compressed JSON logs and the packet bundles. Open a log with `json.loads(gzip.decompress(path.read_bytes()))`. Each entry in `clips` concerns one waveform. The original 1,296 files are identical across the two main backbones. The separate archives of projected features are model-specific.

| Observed values for one clip | Axes in order |
|---|---|
| `encode.matched`, `encode.balanced` and `decode.cross` | Fit, initial question, target question, answer order, A/B logit |
| `encode.blind` | Same, with one writing slot |
| `encode.original` | Same, with the three older fits |
| `encode.full`, `decode.q4_direct`, `decode.bf_direct`, `decode.q8_direct`, `decode.pool4` and `decode.legacy` | Target question, answer order, A/B logit |
| `decode.bf_rebind` and `decode.q8_rebind` | Fit, target question, answer order, A/B logit |

Option order 0 maps A to yes and B to no. Order 1 reverses the mapping. Ties select A. A diagonal slice of `encode.matched` is the uncompressed rewrite, and a diagonal slice of `decode.cross` is Rebind. A diagonal read uses the current stem independently on every request. These slices are broadcast over the initial-question axis only to account for the design weights. Off-diagonal entries of `decode.cross` provide the equal-cost initial-question control. A single trial never observes both option orders or the results of other questions.

[metrics.py](metrics.py) constructs the comparisons, [analyze.py](analyze.py) forms group estimates, and [integrity.py](integrity.py) independently derives both file-pair membership and decisions. The `observations.npz` arrays support numerical checks by group and fit. A second reconstruction starts from the raw responses. The offline [interactive viewer](https://github.com/JianBin0218/mai-final/blob/1fc8c796fedbadca089951f61eb511815012f3fd/final_event_k4/paper/reuse/explorer.html) shows individual successes and losses.

## Endpoints

| Name | Event counted |
|---|---|
| `match` | One correct answer when the initial and target questions coincide. |
| `redirect` | One correct answer when the two questions concern different slots. |
| `match_pair`, `redirect_pair` | Correct on both recordings when only the target sound is changed. In the triads the other sounds are uncontrolled. |
| `both_correct` | Correct for both opposite-label follow-ups from one initial write on the same recording. |
| `F`, `R`, `S` | Two positive and two negative responses in the original-truth or inverted pattern, and their difference. The denominator includes every grid. |
| `row_ceiling` | Upper bound on the paired rate imposed by rows with equal answers. See [the proof](BOUNDS.md). |
| `U` | Sharp upper bound on loss on original pairs given the observed decisions and unknown orientation per target slot. A finite-sample bound, distinct from a bootstrap interval. |

## Separating question timing and coding

The [four-reader analysis](BINDING_EFFECTS.md) uses paired rows under `binding_effects` in the scorecard. In [binding_effects.json](binding_effects.json) the `models/{model}/results/{familiar,unseen}` entries use only the sequential substitutions and Rebind. The four corners are `raw_first`, `raw_current`, `code_first`, and `code_current`. The timing changes are `timing_raw` and `timing_code`. The two coding changes are `coding_first` and `coding_current`. The last minus the first coding change gives the same `interaction` as the coded minus the raw timing change. All three are in percentage points. The `raw_bound` is the difference between the original diagonal and the original row ceiling. Negative values give a vacuous guarantee. Rebind is a secondary arm for MiDashengLM.

## Reweighting questions

The [question mix analysis](NAME_SHIFT.md) is reported in [name_shift.json](name_shift.json). The `counts` entries within a model and cohort are integers in 48ths of a target quartet. `old` and `prior` denote Matched original and redirected success. Each method entry is paired success and the corresponding `_single` key is single accuracy. The denominator is 48 times `n` per name. The `radius` fields are exact fractions of probability mass moved. A null radius for a task criterion means no mixture on these targets fails that point criterion. The contrast with Frame has no criterion or radius.

## Other studies

The [byte chooser](SELECTOR.md), [length study](POSITIONS.md), [per-recording factor code](FACTOR.md) and [paired timing study](SMALL_TIME.md) vary different quantities. The benchmark in [COMPACT_OPUS.md](COMPACT_OPUS.md) accounts for every byte of both files. New code sizes require the same number of decoder positions unless a shortened read is specified. In each model directory the files `controls.json`, `retention.json`, `position_results.json`, `factor_results.json` and `compact_comparison.json` use the same group identities. A group shared between comparisons is still only one group.

[CROWD.md](CROWD.md) uses different endpoints. A pair requires two new questions on one real recording. The primary 198 recordings give 99 intact recording pairs for the exchange comparison. The [generated words](OPEN.md) use two additional prompts per recording from the same source corpus and exactly the same acoustic files. The unedited generations and token IDs are in `open_read` and `open_baseline`. A related [overlap audit](overlap_plan.json) identifies recordings used by earlier experiments. No human follow-up item is counted as another controlled source swap.

The [reproduction guide](https://github.com/JianBin0218/mai-final/blob/1fc8c796fedbadca089951f61eb511815012f3fd/final_event_k4/paper/reuse/REPLAY.md) separates clean CPU replay, verification with the local sound and archive caches and optional new inference. The audio itself, per-recording feature tensors and large pretrained checkpoints are kept outside the release.

## Storage, hardware and follow-up

The `equal_total` rows correspond to [actual archive counts](collections.json), [inputs](collection_files.json) and the [whole-file decision](total_checks.json). The two `total_results.json` files include paired bootstrap results and warm timing. The `same_device` rows are confined to [MiDashengLM](dasheng/device_results.json), where the device changed between encoding and decoding. These are checks of the existing 80 quartets.

The [feature errors](adaptive_errors.json) use earlier recordings. The `adaptive_dev` rows come from `adaptive_development.json` in each model directory, restricted to 16 sequential quartets from the original 64-group transfer cohort. These outcomes belong to method development for the [follow-up](ADAPTIVE.md). The [new source list](reserve.json) and [verified renders](reserve_waves.json) are separate, with the initial label vocabulary under `repeat` and unused question names under `novel`. The word `repeat` here refers to reusing names with different recordings. Both conditions contain all initial and target questions.

The [threshold ceilings](threshold_ceilings.json) use true labels on the old 12-group screen. They quantify the best possible constant correction of fixed logits. The [reference-offset screen](anchor_results.json) reports cross-fitted scores in each reader family and the held-out choice for every quartet. Its four-vector records fit exactly the original byte allocation, including the four BF16 offset values. The training reference bank consumes additional space and estimates a bias using the current question. See the [computation and scope](ANCHORS.md).

## Disclosures

The [empirical check](AUDIT.md) uses anonymized two-column orientation counts, preserving the shared key within each method comparison. Its two [development](audit_dev.json) and [test](audit_test.json) replays contain keys and exact query histories. The [interval check](VERDICT.md) extends this to the original paired percentile decisions. It has [FSD](verdict_fsd.json) and [human](verdict_human.json) tables, with [FSD](verdict_fsd_report.json) and [human](verdict_human_report.json) reports. In a table, axis order for `scores` is row, hypothetical assignment, model, criterion. For `teacher` it is row, assignment, model. Divide signed counts by 192 for rates or rate differences. The `cluster` indices associate two rows with the same bootstrap weight. The order of hypothesized assignments is randomized separately on each row. All comparisons for a row share its answer.

## Progressive access

Each [adaptive packet](ADAPTIVE.md) contains two directions per retained component and one fitted amplitude. The [progressive order](PROGRESSIVE.md) keeps the width and amplitude bytes at the front. Within each model, `plane_headers.json` contains exactly this header in hexadecimal for the 128 earlier files. No directions or model inputs can be recovered from it. The record `progress_errors.json` gives squared relative errors and costs, ordered width lists, the integer gain attained and the corresponding unconstrained-in-rate optimum. It also records the same-byte complete-direction comparison and the cost of independently re-encoding the original features. A [separate optimizer](plane_cert.py) recomputes each single-rate upper bound. In an environment with the development feature tensors, CPU PyTorch and the Qwen projector, `progress_dev.py --measure` reproduces all inversions and errors. `plane_cert.py --capture` checks the recovered original file digests and header bytes.

The `prefix_dev` rows in the flat table concern 16 earlier name-transfer groups per model. Every stream has a code and a divisor relative to 8D, for example `planes4` reads a quarter of the full file under the scheduled order and `whole4` reads that many bytes in complete-component order. `adaptive` here is a fresh pass on the inverse of the full rearranged file. The `full_drift` field counts changes from the prior adaptive pilot's individual decisions. Every model sees only the prefix when scoring a partial file. [The gate](prefix_choice.json) uses the same fraction for both models.

## Additional recordings and comparisons

- The [follow-up plan](followup_plan.json) fixes 128 and 64 quartets, kept separate in every table. For a model directory, `reserve_write`, `reserve_read` and `reserve_opus` contain the original judgments and the fixed full-record and waveform comparisons. `short_prefix` and `short_wave` supply the corresponding half-size controls. In [Qwen](qwen/suffix_results.json) and [MiDashengLM](dasheng/suffix_results.json) reports, `transfer` concerns bytes and agreement, and `task` concerns correctness.
- For [Qwen](qwen/correctness.json) and [MiDashengLM](dasheng/correctness.json), `results/{repeat,novel,human}/estimates` gives accuracy under matched continuation counts. `pair_change_random` is selective paired accuracy less expected random paired accuracy. `fixed` and `harmed` are fractions of all requests, reported as percentages. These estimates also occur in the CSV as study `continuation_accuracy`. See the [exact-count comparison](CORRECTNESS.md).
- The 198 previously used Clotho-AQA recordings have [a new coding comparison](natural_checks.json). The [distinct 80](field.json) have 320 human questions with balanced answers per recording. `field_decision.json` links the [Qwen](qwen/field_results.json) and [MiDashengLM](dasheng/field_results.json) outcomes. Each source is also used for the paired exchange. Bootstrap units are the 40 matched two-file groups. The [plan](field_plan.json) binds these inputs, stages and the unchanged cutoffs.
- For [the retrospective score disclosure](AGGREGATE.md), each model directory has `aggregate_repeat.json` and `aggregate_novel.json`. Decode the count bytes as unsigned integers with axes slot, orientation, writer fit and measurement (new pairs, old pairs, new singles). Each fit contributes 32 units per slot. The two columns for a slot have the same canonical order across policies within one model. Their order may differ across models. [The combined threshold](aggregate_check.json) uses per-model maxima. [The number of compatible assignments](key_volume.json) uses the actual alignment in a separate audit. Long integer counts are strings to avoid precision loss in browsers.

## Short answers and mixed requests

- The first [short-answer test](OPEN.md) uses `open_read` and `open_baseline`. Each model's `open_results.json` has a `primary` subset of 198 files and 396 short questions scored against all three individual answers, including repeats. The primary binary and open analyses use the same original Frame file.
- The [response-format follow-up](REPLY.md) uses [328 held-out questions](reply_inputs.json) and their [three references](reply_annotations.json). The `c` prefix denotes an original recording, `f` a member of the 80 reserved groups of questions, and `w` one of the 84 additional files. The [decision](reply_decision.json) concerns only `f` and `w`, 82 duration-matched pairs. Prefix `c` is a repeated test.
- Records under each model's `reply_write`, `reply_read` and `reply_opus` provide generated text, token IDs, termination flags and file hashes. The prior `open_baseline` provides the raw reference conditions on `c`. For each of the six fits, Matched has four initial questions and two short questions per write, in this order. Other methods have two output strings, one per short question. In [Qwen](qwen/reply_results.json) and [MiDashengLM](dasheng/reply_results.json), `conditions/primary` gives accuracy per short question, while `combined` on the 80 reserved files reports a correct positive, a correct negative and a correct generated answer together. The CSV study names are `short_transfer` and `mixed_answers`. The [independent check](integer_check.py) reconstructs answers and all resampling endpoints using `--replies` or just the first experiment with `--open`.

- [Word agreement](word_agreement.json) is a post-result partition by full-audio reference match and what happens after compression. For a full success we count the same normalized text, a different accepted text, or a loss. For a full error we count the same error, a different error, or a correction. These six counts add to the sample size. `kept` includes both kinds of preserved success. Paired contrasts use counts divided by all prompts.
- The [single-reference sensitivity check](REFERENCE_KEYS.md) stores a zero-based choice among the three original references in each digit of a `key` in [reference_keys.json](reference_keys.json). Use the accompanying `order` of file and prompt indices. For each contrast, `minimum` and `maximum` identify fixed keys attaining their mean and recording-pair interval endpoints. The `crossed` entries use those same keys, while `crossed_bound` allows a different extremum for each fit resample. Only Matched can vary with the fit. The file also records the ordinary any-reference and vote comparison.
- The [timing packet proof](position_archive.py) binds each model's `timing_packets.json` to its earlier `factor_dev` and `positions_dev` manifests. The full records in the former are local binary inputs. The latter includes their individual digests in recording order. Each accepted `position_timing.json` uses these exact bytes. The rejected `position_cross_device.json` has different packet digests on 2 or 6 records and is excluded from all reported latencies.

## Caching and repeated questions

The [four-question check](SESSIONS.md) reads the same half, full and Matched logits used above. [Qwen](qwen/sessions.json) and [MiDashengLM](dasheng/sessions.json) use `results/{repeat,novel,human}`. All rates are percentages. `saved` is the transfer saving against one whole file per session. `repeat` is the percentage of sessions with a suffix fetch. Switch uses 4 + repeat/100 evaluations per session. Fixed uses 4 + 4 × fetch/100. The additional evaluations from enforcing order-independent replies equal 4 × extra/100. `order` counts settings with any order-sensitive reply and `order_success` the subset with order-dependent all-four success. `cached` and `fixed` score all four replies correct with the respective policies. [The implementation](byte_session.py) caches only the received bytes. CLI examples named `session_fixed.json` and `session_switch.json` are excluded from the estimates.
