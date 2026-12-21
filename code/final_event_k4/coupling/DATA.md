# Reading the evidence

All paths below are relative to this directory unless shown with `final_event_k4/`. The two backbone directories are `qwen/` for Qwen2-Audio-7B-Instruct and `dasheng/` for MiDashengLM-7B-1021. The memory writer and reader always belong to the same backbone.

## Design and provenance

| Record | Purpose |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | Original primary estimand, conjunction, failure criteria, controls and resampling |
| [BRIDGE.md](BRIDGE.md) | Transfer of one frozen direction per backbone to the new writers |
| [DOMESTIC.md](DOMESTIC.md) | Separate single-question check for unmodified recordings |
| [SOURCE_CHANGE.md](SOURCE_CHANGE.md) | Four- and eight-answer identities and fixed-text cancellation |
| [PRECISION.md](PRECISION.md) | Post-cast implementation check for original writers |
| [RUN_LOG.md](RUN_LOG.md) | Job history and recovery |
| [fit_design.json](fit_design.json) | Frozen inputs and exact model revisions |
| [reference.json](reference.json) | Independent checks on the six archived writers, their schedules, directions and readout banks |
| [training.json](training.json) and [schedules.json](schedules.json) | All 192 training mixtures, paired assignments by seed and order |
| [eligible.json](eligible.json) and [exclusions.json](exclusions.json) | Pre-download candidate pools and hashes, prior source exclusions and forbidden pairs |
| [sources.json](sources.json) and [mixtures.json](mixtures.json) | Selected parents, question names, URL and byte identities, bits, gains and rendered wave hashes |
| [prior_pcm.json](prior_pcm.json) | Counts and digest of the historical 44.1 kHz comparison |
| [read_design.json](read_design.json) and [score_design.json](score_design.json) | Exact evaluation prompts, states and linkage to the completed fits |
| [domestic_sources.json](domestic_sources.json), [domestic_audio.json](domestic_audio.json) and [domestic_plan.json](domestic_plan.json) | Video exclusions, speech crossing, public audio identities and locked checks |
| [execution.json](execution.json) and [events.jsonl](events.jsonl) | Ordered device accounting and raw process exits |
| [counts.json](counts.json) | Separate integer tallies for the central tests |
| [primary.json](primary.json) | Conjunctions of the two model decisions on sequential FSD50K |
| [results.csv](results.csv) | Selected outcomes and contrasts with both interval types, all multiplied by 100 |

`training.json` references the original ESC training sounds. The mixture groups in this study have no crossover with earlier project recording IDs under the declared inventories. The checks concern the project's writer training and development data. They cannot establish foundation-model pretraining independence, label completeness, semantic equivalence of every category mapping or absence of transformed duplicates.

### Sources and credit

- ESC-50 is by Karol J. Piczak. The study uses the [official repository at the pinned revision](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6). See the dataset's original attribution and terms. The archive contains a derived peak envelope for one earlier illustration.
- FSD50K is by Eduardo Fonseca, Xavier Favory, Jordi Pons, Frederic Font and Xavier Serra. See the [FSD50K dataset](https://zenodo.org/records/4060432). Each selected clip retains the Freesound ID, a hashed uploader identifier, the source license, the pinned mirror URL and a file digest. The original file page can be found via `https://freesound.org/s/` followed by the numeric ID. The development and evaluation partitions were used as an audio pool for an independent writer experiment.
- The DESED public evaluation set is by Nicolas Turpault, Romain Serizel, Ankit Shah and Justin Salamon. The [original public release](https://zenodo.org/records/4560759) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and supplies the audio and annotations. We include the unmodified `public.tsv` label table at `final_event_k4/cache/repair_fresh/public.tsv` for selection replay. Its SHA-256 is recorded in the domestic manifest. Our group assignments and question prompts are derived from these labels.

The package contains no raw recording or foundation model. Review the original source and model terms if restoring or sharing those materials.

## Raw data per model

Each `fit/<seed>/<arm>.json` report records the initial and final writer identities, all 384 losses and training hit counts, duration, checkpoint and final-audit digests. The corresponding `.pt` file holds three small parameter tensors. `<arm>-train.json.gz` contains all final decisions on the training mixtures, with axes recording × writing question × reading question × layout × logit. There is one writer entry for the question-independent arm. Each seed has a separate optimizer for each arm.

Each `test/<corpus>-<group>.json.gz` contains the 8 renders crossing the four source combinations and two timings. Within each render, the array `full` contains full audio scores, `policy` contains six seeds per fresh arm, and `ref` holds the three original writers with interventions. The array descriptions are in `read_design.json / fields`. Both `edit` and `sham` on a fresh writer use the common archived direction pair. The original writers use their own respective directions. Checkpoint-specific directions and pre-existing ridge banks are supplied frozen inputs. `test/complete.json` stores record hashes, local state digests and direction diagnostics.

A candidate question index is one of 0, 1 in source slot 1, or 2, 3 in slot 2. In the controlled data the order of selected candidate pairs is (0,2), (0,3), (1,2), (1,3). For writing index `w` its opposite-label donor is `w ^ 1`. The two independent targets in increasing index order are (2,3) for writers 0 and 1 and (0,1) for writers 2 and 3. At each prompt the last two axes are layout × logit, each of length two. Layout 0 uses A=yes, B=no, and layout 1 uses A=no, B=yes. Direct choices substitute present and absent. Compare the A and B logits, award an exact tie to A and then decode the letter according to its layout. No softmax over text is needed.

Each `domestic/<group>.json.gz` has four unmodified recordings. Writer 0 or 1 asks about a non-speech event. Reading index 2 asks the speech question. `full` uses target × layout × logit. Each fresh writer's `core` is writer × target × layout × logit. Each original writer's `core` adds an intact, edited or sham condition before the target index. The stored role labels are X with speech, X without annotated speech, Y with speech and Y without annotated speech, in that order.

## Understanding reported numbers

`summary.json` gives per-corpus and per-timing outcomes. For example, `datasets → FSD → seq → est → agree → S` is the primary signed measure under agreement training. Its five entries are the point estimate, the lower and upper source-bootstrap limits, and the lower and upper crossed source-and-seed limits. Estimates are fractions unless otherwise specified. The `seeds` entry retains every individual estimate. `groups.csv` contains unscaled outcomes by group, run and condition. Empty cells indicate an inapplicable measurement. `domestic_summary.json` uses the same five-number convention. `domestic_groups.csv` gives group means over seeds. The number of independent resampling units is 64, 16 or 32. Neither prompt count nor trial count is the bootstrap sample size.

| Measure | Interpretation |
|---|---|
| `F`, `R`, `S` | All four replies follow the two writing truths, all oppose them, or the signed difference F minus R |
| `strict`, `other_layout`, `nontied` | Signed measure requiring agreement across both layouts, using different layouts for the two reads, or counting any tie as failure |
| `match`, `redirect` | Individual accuracy on the original or opposite-slot question |
| `match_pair`, `redirect_pair` | Both answers correct when only the source the reader asks about changes across clips |
| `both_correct`, `neither` | Both read questions on one clip right or both wrong, given a single memory |
| `rank` | Included candidate has larger yes margin than its alternative, after averaging layouts and splitting ties |
| `signed_eight`, `signed_sixteen` | Signed difference of complete agreement and opposition across two fixed-text acoustic variants, for one or both orders |
| `alignment` | Twice the fraction of single replies agreeing with the writing label minus one |
| `gain_joint`, `gain_inverse` | Edit minus sham for joint transitions toward the donor truth or away from it |
| `P`, `H`, `interaction` | Path-averaged contributions of the scalar and remainder to alignment, and the two-by-two interaction |
| `adjusted` | Edit minus sham in single-answer agreement with donor truth |
| `axis_accuracy`, `coord_rank` | Archived threshold accuracy or scalar ordering of the two writing prompts on one waveform |
| `ridge_center`, `ridge_flip` | Frozen target classifier accuracy at the training midpoint, or fraction changing after scalar replacement |
| `present_rank`, `absent_rank` | Ordering of the same noun across physical presence and absence after changing the writing template |
| `present_read`, `absent_read`, `direct_read` | Edit minus sham in agreement with the affirmative donor truth under different read prompts |
| `T` | Speech yes rate after an annotated-event write minus after an alternative write, on unmodified recordings |
| `speech_pair` | Both speech decisions correct across different videos with the same domestic event and writing question |
| `gain` on DESED | Edit minus sham for one speech reply switching from recipient truth to donor truth |

Rows ending in `_minus_` followed by another condition use paired, within-group differences. For full audio no writer seed applies. The two hybrid conditions in the original writers are reciprocal transplants. The centered ridge condition is a diagnostic calculation only. The model never answers from that centered state in this study.

`source_change.json` repeats the main estimate via acoustic substitutions, including statistics for both layouts. `state_audit.json` records CPU checks against the local float32 state cache. `precision.npz` contains the bfloat16-input probe scores and realized displacement measurements indexed in `mixtures.json` order, then original writer seed, writing index and outcome. Score arrays end in four conditions × two opposite-slot targets. Geometric measurements follow `precision.py / GEOM`. `precision.json` compares these to the stored decisions. Exact regeneration of the compressed precision inputs requires the separate state arrays.
