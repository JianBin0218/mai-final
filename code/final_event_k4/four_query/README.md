# Four acoustic inputs per question

The [earlier course paper](https://github.com/JianBin0218/mai-final/blob/1fc8c796fedbadca089951f61eb511815012f3fd/final_event_k4/paper/submission/report.pdf) tested whether an audio memory that costs the same as four BF16 vectors can support follow-up questions. It worked with 256 or 51 acoustic inputs to a frozen model. The shorter choices on familiar names were 128 and eight. The original four-position versions lost too many original answers.

Here the constraint applies twice. Store exactly 32 KiB on Qwen2-Audio or 28 KiB on MiDashengLM. For each question give the language model four acoustic embeddings in one call. The memory may use features of the recording at ingestion. Our Fixed and Wide writers have no access to the question at that time. The comparison writers can use an earlier or current question.

[Development plan and decision criteria](PLAN.md) · [First source list](evidence/parents.json) · [Withheld-name protocol](TRANSFER.md) · [Single-record interface](record.py) · [CPU tests](test_cpu.py)

## What a failure on another question tells us

[CarryKV, Section 5.4](https://arxiv.org/pdf/2612.12618#page=8) tests a text cache on its original question and other questions across swapped histories. [Zheng et al.](https://arxiv.org/abs/2612.16320) find that focusing summaries on an immediate question can cost later answers. In audiovisual QA, [Wang et al.](https://arxiv.org/abs/2611.23085) select reusable tokens before any question. Our design manipulates the truth of the earlier prompt independently of the target sound. It separates complete tracking of that truth, complete reversal and responses that never change under either earlier prompt. Training can change the sign of the first contrast even while both families of fits repeat their own first answers.

Let d be the share of **all** trials in which the target response stays unchanged on each recording across both earlier cues and neither cue answers the pair correctly. The gain J on unchanged responses uses the same denominator. With only M, P and signed tracking S, the sharp lower bound on J never exceeds zero. Adding d gives a positive lower bound exactly when d > 1 − M. This certifies a property of the sample. Resampling asks a separate question about uncertainty. The [proof and design](mix_extension.md) include the full feasible range. The [exact check](mix_theory.py) enumerates 4,096 deterministic responses and verifies all ten vertices. The [new experimental report](mix_study.md) compares the ranges, direct estimates and sampling intervals.

[Omitting the writing question](mix_blind_results.md) separates removing the prompt when using a fitted Matched+ writer from training without it at the same exposure. These two question-independent controls keep the original language-model architecture and read positions. Neither changes the main development choice.

The [change-rate analysis](mix_use.md) asks when a single static writer beats every one of the seven early recipes on a mix of repeated and changed questions. It uses the observed pairs or individual answers from the same 48 quartets. This post hoc sensitivity check leaves all selection and original-retention criteria in place.

### A second intervention at the same exposure

The [main plan](mix_protocol.md) changes which question enters the original language-model writer on 0, 6.25, 12.5, 25, 50, 75 or 100 percent of training examples. Within each seed we reuse the initialization, examples, read prompts, targets, answer layout, batch order and 448 updates. On 32 development quartets, seed 17 picks the highest follow-up score subject to retaining original performance within five points of 0%. Five other fits evaluate those choices on 48 additional quartets. Both choices stayed the same after [three secondary development checks](mix_between_results.md).

| Reader | Chosen training share | Original | Follow-up | Fixed | Fixed minus chosen original in points | Fixed minus chosen follow-up in points |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio | 25% | 66.43% | 8.96% | 72.24% | +5.81 [−1.02, +14.12] | +63.28 [+57.59, +69.01] |
| MiDashengLM | 0% | 67.73% | 6.58% | 72.86% | +5.13 [+1.12, +9.19] | +66.29 [+60.16, +72.41] |

Fixed passes all three criteria against both selected writers. Against 0%, Qwen's original difference is −1.61 [−5.73, +2.58] points, missing retention. On Qwen, 25% training gains 2.21 points on follow-ups but loses 7.42 points on originals relative to 0%. MiDashengLM's development choice keeps the original recipe. Even a [fixed lottery over the seven recipes](mix_frontier.md) has a large shortfall under retention. This is a comparison of specific training schedules. Several fits struggled on the training examples themselves.

The six frozen Cued fits on these **same 48 groups** again show gains outside full tracking or inversion. These are +27.59 [+21.92, +33.68] and +5.13 [+2.27, +8.25] points. All leave-one-fit intervals stay positive in this sample. Invariant contributions are +18.62 [+14.43, +23.11] and +1.19 [−0.72, +3.52]. The [report](mix_study.md) also gives equal-name and 32-group checks. Forty-three of the 192 uploaders contributed other material to the previous 40 groups. The 32-group subset excludes them.

[Pretest choices and weights](evidence/mix/lock.json) · [Additional no-question lock](evidence/mix/blind/lock.json) · [Results and sensitivities](evidence/mix/results.json) · [Transfer to the earlier natural files](evidence/mix/natural.json) · [Change-rate sweep](evidence/mix/use.json)

## Replacing an earlier question and replacing the writer

[Follow-up estimates](review_study.md) · [Decision rules](review_protocol.md) · [Reference sensitivity](review_reference.md) · [Cue oracle](review_scope.md) · [Exact limits](review_region.py)

A two-stage test separates the identity of the writing question from the effect of replacing a writer. The 80 familiar-name quartets motivated the diagnostic. The follow-up uses [40 distinct groups](evidence/review/parents.json) and compares Matched+, Cued and Fixed under the same exposure. Matched+ is the original language-model writer with the larger training set. The two starred systems choose their own data and epoch from the same eight candidates as Fixed. The [budget ledger](evidence/review/budget.json) reports both exposure and measured training time. Timing, architecture, optimizer, and accelerator work can differ. The earlier software kept the randomization rule and seeds without saving the exact GPU permutations. The new language-model fits also archive their question and layout order.

On a pair of recordings keep the target question fixed and try each of two earlier writing cues, then the target itself. Measure current minus earlier paired accuracy within a fit. Divide the net change on trials with invariant earlier replies by the total trial count. The first two accuracies and the signed direction score alone cannot establish a positive contribution on these trials. Appendix B characterizes every compatible value. Run `python3 -B final_event_k4/four_query/review_region.py` for an independent proof by rational arithmetic. Adding `--complete` also matches the tensor implementation to every case. The constructive check recovers 9,929 feasible points from mixtures of the nine vertices.

On the [40 new quartets](evidence/review/controlled.json) both readers meet the planned test for Cued. The net gain outside complete following and inversion is +28.88 pp on Qwen and +3.23 on MiDashengLM. Omitting the pilot brings the second interval across zero. The stronger invariant contribution is +20.89 and −0.13 pp. The same outcome can occur under two opposite earlier labels for reasons other than a lack of dependence on those labels. The claim concerns observed responses.

| Four inputs · new 40 | Matched+ original | Matched+ follow-up | Fixed | Fixed − original (95% CI) | Fixed − follow-up (95% CI) |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | 69.38% | 6.12% | 67.16% | −2.21 [−6.95, +2.19] | +61.04 [+54.57, +67.37] |
| MiDashengLM | 63.57% | 6.21% | 68.72% | +5.16 [+0.03, +10.68] | +62.51 [+56.68, +68.39] |

Differences in points resample quartets and fits. With equal exposure Qwen's lower limit misses the original −5 point retention rule. Selecting the writer checkpoints independently gives the same decision. Against either Cued recipe, Fixed passes in both readers.

On natural recordings a pair comprises two questions about the same recording. The original six fits on each side used aligned seeds. The follow-up estimates the complete empirical bootstrap distribution over those six fits under all 720 pairings and under independent draws. The replication fits each side ten more times on disjoint seeds with no reselection. Keep the 100 balanced recordings separate from the 20 additional, unbalanced recordings.

**Ten fresh fits give a different answer from six paired fits.** Only 296 of 720 Qwen pairings reach the original margin under the full empirical bootstrap law. On the 100 files, supervised Lab minus original Matched is +0.59 [−13.84, +10.69] pp on Qwen and +25.16 [+17.08, +33.36] on MiDashengLM under independent fit resampling. Only the second reader passes all five criteria. Against the equal-exposure reference Matched+, the corresponding contrasts are +4.24 [−10.74, +15.40] and +19.78 [+12.92, +26.93] pp. Neither reader passes on the 20 stress files.

All ten Qwen fits count. The parent for seed 2015 reached 48.64% training accuracy in epoch two. Its Wide and Lab descendants scored 3.875% and 3.625% on paired human questions. The other nine Lab fits scored between 63.25% and 69.375%. This prompted a [separate design for training stability](stability.md). The six-fit and ten-fit decisions are unchanged.

**The training problem recurred in one of 30 new Fixed runs.** In the [additional Qwen sample](stability_results.md), Fixed seed 4124 had 48.34% training accuracy in epoch two. After adaptation, it scored 4.75% on the 100 balanced files. The other 29 Lab fits scored at least 62.625%. A one-sided binomial upper limit for a training flag is 14.86%. Neither the decision to keep a run nor its horizon depends on this flag.

With all 30 fits, the five lower limits pass on both the 100 files and the 20 stress files. Lab minus M is +4.01 [−3.05, +10.65] and +6.94 [−1.39, +16.53] pp respectively. The primary reference remains the 192-mixture Matched writer. The extra sample reuses recordings and covers only Qwen. It cannot establish joint replication across the two readers.

For one allowed training retry, a flagged run takes a second draw unconditionally. Evaluate all 870 ordered choices on each side and resample the 30 training runs before forming pairs. On 100 recordings the estimated change in the Lab score is +2.06 [0.00, +6.03] pp, with an average of 1.033 attempts for Fixed. The change is uncertain. Only one set of weights is used at retrieval. The [locked comparison](evidence/review/stability/lock.json) retains every initial fit.

[Same records on different hardware](evidence/review/retrieval.json) compares retrieval on RTX PRO 5000 Blackwell and RTX A6000. Of 56,000 A/B decisions per reader, 268 change on Qwen and 413 on MiDashengLM. All ten-fit threshold decisions on the 100 balanced files remain the same.

## Original four-input study

The [study](../paper/four/report.pdf) reports a separate evaluation on all 80 new FSD50K source quartets. The frozen readers use 26 familiar event names in combinations across the two time slots that were excluded from writer training. The new writer, **Fixed**, passes all three pre-specified criteria on both backbones. We score each stored file after reading back the BF16 bytes. A paired success means getting a question right on both recordings of a substitution, in the same option order.

| Paired accuracy in % unless marked | Qwen2-Audio | MiDashengLM |
|---|---:|---:|
| Matched writer, original question | 64.71 | 59.88 |
| Matched writer, changed question | 6.96 | 5.77 |
| Earlier four segments | 19.34 | 54.53 |
| Earlier short read | 64.79 | 63.83 |
| Full four-bit file | 65.56 | 66.95 |
| Fixed, original and changed | **69.28** | **71.93** |
| Fixed, single answers in % | 84.17 | 85.55 |
| Change in original pairs, pp | +4.57 | +12.04 |
| Change in redirected pairs, pp | +62.32 | +66.16 |

The [complete estimates](results.json) include both bootstrap schemes, one value per fit, the planned sensitivity checks, and the other training conditions. The critical lower bounds still pass when resampling training seeds and source quartets together. The lower limits for gain on changed questions, change on original questions and single accuracy are +57.30 pp, +0.25 pp and 81.84% on Qwen and +61.57 pp, +5.49 pp and 83.39% on MiDashengLM. The 95% intervals are pointwise.

A descriptive follow-up counts paired decisions that changed correct status. Matching the six fits by seed leaves 4,132 of 4,970 originally correct Qwen trials correct. The new writer gains 1,189 and loses 838. For MiDashengLM it retains 4,088 of 4,599, gains 1,436 and loses 511. Reassigning the six fits in all 720 ways gives 798–869 and 477–540 losses, respectively, with the same net gains. These counts include repetitions over layouts and fits. The sampling unit is a source quartet. The interactive [pair viewer](../paper/four/four.html) shows both improvements and regressions on the changed question.

### Which question reaches the selector?

The reader always sees the current question. In the first row below we change only the question reaching the trained selector. In the second we replace the selector with a separately trained Fixed writer. Reported changes are percentage points with paired 95% intervals resampling both fits and quartets.

| Change on the 80 familiar-name quartets | Qwen2-Audio | MiDashengLM |
|---|---:|---:|
| Cued with the current question versus Cued with the earlier one | +31.28 [27.17, 35.53] | +5.11 [2.38, 7.96] |
| Fixed versus Cued with the current question | +9.51 [5.23, 13.85] | +0.53 [−1.94, 3.12] |
| Fixed versus a refitted quarter prior with gains and offsets | +21.15 [16.21, 26.12] | +5.66 [2.42, 9.10] |
| Extra full-length sources versus repeating the original set | +2.02 [−0.42, 4.53] | +2.03 [−0.65, 4.74] |
| Cropping those extra sources versus using their full length | +4.08 [1.26, 6.77] | +6.26 [3.59, 8.97] |

Using the current question helps the trained selector on both models. A separately trained writer can also succeed before it receives any question. The last two rows compare equal numbers of updates and labels. Only the crop comparison has a positive lower limit on both models. We selected the epoch on the Fixed development scores, so this comparison does not establish the best achievable result for Cued.

## What is learned

Each recording has a duration of 10.25 seconds. Encode a temporary four-bit record with the existing training-only projection. For a frame let z be its whitened, quantized and restored coordinates. For each of four slots score all frames with a learned linear functional of z. Give frames inside that slot's temporal quarter a logit bonus of four. Take a softmax, average the unwhitened coefficients, undo the projection and apply one learned gain and offset per output dimension per slot. The record holds these four BF16 vectors in time-slot order, in little endian. It has no header. Its width and the fixed timing convention belong to the model.

Training uses the native binary answer loss on a frozen decoder. A comparison arm lets the current stem modulate the four queries while leaving feature values untouched. Its read step scans every coefficient of a saved four-bit file. The fixed arm receives a constant in place of the stem. The frame key projection and constant query can then be multiplied together once. The [compiled writer](fixed.py) needs just four linear functionals and the gains and offsets in addition to the shared projection. The four-bit file is temporary and can be discarded after conversion. The study keeps both representations on disk solely to run comparisons.

| Model | Frame count | Active coordinates per frame | Shared learned floats after folding | Stored bytes per clip |
|---|---:|---:|---:|---:|
| Qwen2-Audio | 256 | 256 | 33,792 | 32,768 |
| MiDashengLM | 51 | 1,056 | 32,896 | 28,672 |

The input to the reader is one memory plus one suffix in one option order. It uses the frozen model weights, [midpoint rotary positions and proportional attention](../reuse/positions.py) of four equal time regions. The indices are spaced apart. No missing acoustic embeddings are evaluated. A development ablation uses consecutive positions and the default causal mask.

## Why a fixed writer can be folded

For a particular slot write the training score before its temporal bonus as the inner product of a 64-dimensional query and a linear key map applied to z, divided by eight. When the query is constant, associativity moves the key map to the query. The remaining inner product has one coefficient per input coordinate. This is exact over real numbers. See the [numerical and serialization checks](check_fixed.py) for what rounding can change.

For the stem-dependent comparison, equality of the pooled means has a stronger implication. For a single recording let a and b be the two softmax distributions obtained with scorers u and v and the same prior. Let μ denote the weighted mean of z. Subtracting the two log-softmax equations and summing against a − b gives

$$
D_{KL}(a\Vert b)+D_{KL}(b\Vert a)=(u-v)^\top(\mu_a-\mu_b).
$$

The normalizers cancel because both distributions sum to one. Equal means imply zero symmetric divergence and hence identical weights. With nonzero scales, independent basis columns and nonzero gains, the same holds for the slot output before BF16 rounding. Different allocations of attention cannot in general be replaced by a single vector while preserving that exact representation. Correct answers require much less. Training a separate static writer tests whether one representation will suffice for the decisions.

## Cost of a request

The audio encoder runs once per recording. Both methods below start with the same temporary four-bit projection. Its dense matrix product costs $TDr$ multiply-accumulates (MACs). The shared transform file contains the FP32 center, 1,056 basis vectors and their scales. Qwen uses only the first 256. The weights and transform of Fixed can stay at ingestion. The alternative Cued needs both its weights and the active transform at the requesting machine.

| Per-record or per-question cost | Qwen2-Audio | MiDashengLM |
|---|---:|---:|
| Creating the projection, once per recording | 268,435,456 MACs | 193,019,904 MACs |
| Fixed pooling and reconstruction, once per recording | 4,718,592 MACs | 15,569,664 MACs |
| Fixed, frame coordinates rescanned per question | 0 | 0 |
| Cued, frame coordinates decoded per question | 65,536 | 53,856 |
| Cued selection and reconstruction per question | 8,978,432 MACs | 19,043,456 MACs |
| Cued, learned selector and affine parameters | 311,808 | 326,144 |
| Either method, acoustic positions per question | 4 | 4 |

For Fixed the three products are scoring, pooling and basis reconstruction, giving $8Tr+4rD$ MACs. Cued uses a 64-dimensional projection of a stem, frame keys, four attention rows, pooling and reconstruction, giving $64D+64rT+256T+4Tr+4rD$. These counts cover matrix products outside the encoder and decoder. The conversion also unpacks nibbles, restores signed squared coefficients, scales coordinates, adds four quarter priors, takes four length-$T$ softmaxes, applies a per-slot affine map and rounds $4D$ numbers to BF16. Cued sums and normalizes token embeddings, computes gated queries and uses the same temporal and affine operations. Both readers construct a short position array and attention mask. All reported reader timings include these operations where needed and synchronize the GPU. Clip encoding, disk access, model loading and tokenization of cached prompts are outside the request timer.

## One recording

Use the repository's configured model environment and [original feature interface](../reuse/INTERFACE.md). The writer and the model must match. A frame file and a four-vector file have the same size, so keep their filenames distinct. The example uses one fit (17) without an ensemble. The remaining seeds are 23, 41, 53, 67 and 79.

```sh
q=final_event_k4/four_query
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Start from previously stored four-bit Frame bytes, using just CPU.
taskset -c 0-3 .venv/bin/python -B "$q/record.py" qwen convert four.bin frame.bin
taskset -c 0-3 .venv/bin/python -B "$q/record.py" qwen inspect four.bin
# Or start from one 10.25-second mono recording, writing to a different file.
taskset -c 0-3 .venv/bin/python -B "$q/launch.py" record qwen write other.bin example.wav
# Compile the Wide writer once, then encode mono audio using just these shared parameters.
taskset -c 0-3 .venv/bin/python -B "$q/record.py" qwen compile wide-writer.npz
taskset -c 0-3 .venv/bin/python -B "$q/launch.py" record qwen write wide.bin example.wav --compiled wide-writer.npz
# In a fresh process, after removing access to the waveform.
taskset -c 0-3 .venv/bin/python -B "$q/launch.py" record qwen ask four.bin \
    "Can you hear typing on a keyboard?" "Can you hear an engine running?"
```

Use `wide.bin` in place of `four.bin` for the full-width version. The compiler needs the original shared transform and the fitted parameters. Once compiled, ingestion needs the encoder and three FP32 matrices per model and seed, 192 or 168 KiB plus the container. It no longer loads the projection basis. The same reader handles both formats. Fixed uses the 10.25 s training length. Wide accepts mono clips from 10.25 to 30 s, assigns relative quarters at ingestion and always exposes the same training geometry at retrieval. The 10.25 s in an inspection receipt describes the reader's positions. There is no duration field in the file.

The command refuses to overwrite a file. It prints the scores of A and B. Option A wins ties. The default first option is Yes. Pass --layout 1 to reverse the two options. The controlled test uses both orders independently. No previous question enters the record or the next call.

## Data and scope

The original 192 mixtures come from 48 ESC-50 templates. The larger training sets add 1,152 mixtures from 841 other historical ESC-50 parents. [The manifest](training_sources.json) gives the Git blob of each source. No new combination of target classes is introduced. Repeating the original 192 seven times provides identical label sequences, updates and schedules. A second control keeps the temporal bonus fixed and trains only gains and offsets. Comparing a trained selector with a different cue measures cue use within one set of weights.

The 32 FSD50K development quartets are previously analyzed recordings. The confirmation uses 80 quartets with 320 different parents and uploaders, 26 familiar names and untrained cross-half combinations. Known parent IDs from earlier work remain excluded. An uploader from an unrelated historical project can appear in this cohort. Twelve whole quartets also meet the earlier, broader uploader ban. The previous 80 familiar and 64 withheld-name groups are retrospective. The task has two non-overlapping five-second slots. The [natural-recording check](human.json) below uses human questions and a different definition of a pair.

## What is compared

Choose the expansion and the stopping epoch once for the fixed writer using seed 17 on development. Compare the same recipe with the current stem modulating the selector, the same selector cued with either previous stem from the other time slot, the same initialization with a constant cue, and a refitted gain and offset with no learned attention. Two further controls at that exact epoch separate training exposure from variety. Comparing full-length additional recordings with seven repeats of the originals changes the training sources and signal preparation. Cropping those same additional recordings changes both duration and which parts of the source are audible. The original Matched writer is the retention reference. Its training budget differs from the new writer's.

Each score is an arithmetic mean of the six individual fits. A deterministic comparator contributes one answer per layout. The closed-vocabulary centroid rules know the two halves, match the maximum cosine to a training prototype, and do not invoke a language model. Their one answer is copied across layouts for bookkeeping. All native readers decide A or B separately for each order, with ties awarded to A. The two bootstrap summaries use the same 20,000 resamples of whole source quartets. The second summary also samples six fit indices with replacement and keeps that selection fixed across all quartets and conditions in a draw.

**Earlier length selection.** The earlier study [bounded the loss over all possible orientations of the two names in each slot](../reuse/retention.py). We compute that quantity as a diagnostic after selection, keeping its original diagonal decisions. The first experiment and the later rerun used for selecting a length disagree on 26 of 6,144 Qwen development choices and 192 of 6,144 MiDashengLM choices. The training target uses the first archive. Both versions of the loss bound are retained. On each new quartet every method uses the same reference. This check cannot change which training recipe goes to confirmation.

## Follow-up on the width used at ingestion

The first width experiments were exploratory. They followed the primary comparison and the 42.01% retrospective Qwen result on withheld names. The first confirmation above concerns the four-bit Fixed writer. A [separate design](TRANSFER.md) froze the subsequent test of **Wide** before we opened the second set of new recordings.

A four-vector record can store any four embeddings, even when the transient frame representation used for training cannot reconstruct all coordinates. Keep both models, all six selected fits, offsets, gains, prior and reader geometry. Change only the computation before BF16 serialization. There is no new loss, fitted parameter or model selection. Let $X_t$ be the full projected output of the frozen audio encoder. In the absence of quantization, the linear attention scores can be written as

$$
c_j^\top \operatorname{diag}(\sigma)^{-1} B^\top(X_t-\mu)
  = w_j^\top X_t - w_j^\top \mu,\qquad
w_j = B\operatorname{diag}(\sigma)^{-1} c_j .
$$

The second term is constant across time and vanishes from the softmax. A perturbation orthogonal to the columns of $B$ cannot change the original file. Using $X_t$ as the values lets its weighted mean enter the four embeddings even when the scores are unchanged. The full-width writer uses $w_j$ and $X_t$ directly. It needs only $12D$ shared floats and $8TD$ multiply-accumulates after the encoder. Its record size and retrieval procedure are unchanged. This folding is exact for the unquantized scoring rule. Switching off quantization or restoring the original values can alter the answers.

Use the same 80 familiar-name quartets from the new study and the historical 64 withheld-name quartets. All are retrospective for this analysis. Cross the two score sources (quantized and full-width) with the two value sources (reconstructed and original). Compute all four variants from the same encoder call, save each file and read them in separate model processes from ingestion. The main diagnostic compares full width on both paths against the reproduced four-bit writer. Report all four conditions with the same resampling scheme and include the difference from the original Matched reference. The two intermediate variants explain any changes and cannot replace the full-width endpoint.

If the full-width endpoint improves Qwen's mean on withheld names while leaving both readers within five points of their original reference on familiar names, also compare that endpoint with the four-bit writer on the historical 128 repeat-name and 64 further-name groups. Those recordings have prior results from the long-read study. They cannot establish a new prospective claim. No alternative endpoint will be selected from these comparisons.

### Results of those retrospective comparisons

| Reader | Groups | Matched original | Fixed | Keys | Values | Wide | Wide − Fixed (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2-Audio | 80 familiar | 64.71 | 69.08 | 69.23 | 69.04 | 69.01 | −0.07 [−2.32, 2.14] |
| MiDashengLM | 80 familiar | 59.88 | 71.93 | 71.86 | 71.58 | 71.47 | −0.46 [−1.68, 0.81] |
| Qwen2-Audio | 64 withheld | 50.90 | 42.01 | 42.15 | 52.21 | 52.56 | +10.55 [7.63, 13.56] |
| MiDashengLM | 64 withheld | 52.26 | 66.31 | 66.24 | 67.72 | 67.64 | +1.33 [−0.05, 2.88] |
| Qwen2-Audio | 128 repeated | 49.02 | 39.46 | — | — | 51.42 | +11.96 [9.90, 14.01] |
| MiDashengLM | 128 repeated | 51.10 | 65.44 | — | — | 67.04 | +1.60 [0.55, 2.67] |
| Qwen2-Audio | 64 further | 33.98 | 34.42 | — | — | 40.45 | +6.02 [2.91, 9.11] |
| MiDashengLM | 64 further | 40.97 | 59.57 | — | — | 60.21 | +0.63 [−0.88, 2.20] |

The last column resamples intact quartets and paired training fits. Qwen benefits on the three historical cohorts with withheld names. Neither model shows a clear improvement on familiar names. The familiar-name Qwen rerun used a different encoder device. That changed 159 of 15,360 A/B choices, giving Fixed 69.08% here and 69.28% in its primary test. The table uses the new encoder pass for all conditions in each contrast. The dashes indicate that only the endpoints were run after the initial comparison.

## Additional checks at four positions

The [second prospective design](TRANSFER.md) fixes the test of Wide and the Qwen value intervention on 80 further quartets. The [parent list](evidence/transfer/parents.json) and [rendering record](evidence/transfer/mixtures.json) preserve all 320 sources. We compared each decoded source with 6,300 earlier fingerprints. The Qwen test uses the four-bit and full-width versions of both the scores and the pooled values, then separates the change inside the retained subspace from the change outside it. All alternatives use the same frozen output map and one read of the serialized vectors. See the [paired estimates](transfer.json), [option scores](evidence/width/) and [earlier diagnostic cohorts](width.json).

### What the second prospective test found

Wide met the three joint criteria on both models. The Qwen mechanism test also passed. The conclusions agree when resampling only new source quartets and when also resampling fits. All 80 groups were retained, with 320 new parents and 320 distinct uploaders. The 31 exact question stems did not occur in writer fitting. They were present in earlier evaluations. Related concepts may have appeared in training or pretraining.

| On 80 new groups (%) | Qwen2-Audio | MiDashengLM |
| --- | ---: | ---: |
| Matched, original | 37.99 | 43.57 |
| Matched, changed | 7.11 | 6.56 |
| Uncompressed, direct | 23.52 | 64.84 |
| Quarter prior | 2.81 | 41.09 |
| Fixed | 33.92 | 61.11 |
| Replace only scores | 33.83 | 61.28 |
| Replace only values | 40.42 | 62.79 |
| **Wide** | 40.48 | 62.73 |
| Wide, single answers | 69.41 | 80.92 |

| Paired difference (pp), 95% interval | Qwen2-Audio | MiDashengLM |
| --- | ---: | ---: |
| Wide − Matched on original pairs | +2.49 [−2.67, 7.21] | +19.17 [9.39, 31.58] |
| Wide − Matched on changed pairs | +33.37 [29.77, 36.79] | +56.17 [52.16, 60.20] |
| Wide − Fixed | +6.56 [3.96, 9.22] | +1.63 [0.35, 2.98] |
| Values − Fixed | +6.50 [3.83, 9.23] | +1.68 [0.26, 3.18] |
| Values − Keys | +6.59 [3.93, 9.32] | +1.51 [0.04, 2.99] |
| Only the residual outside the basis − Fixed | +6.60 [4.11, 9.15] | +1.34 [0.05, 2.59] |
| Only in-span error corrected − Fixed | +0.44 [−0.26, 1.16] | +0.42 [−0.27, 1.07] |

The intervals in the second table resample whole quartets and paired fits. The three planned Qwen contrasts, in order, have intervals [4.30, 8.80], [4.21, 8.74] and [4.34, 8.79] when holding the six fits fixed. MiDashengLM's corresponding contrasts are descriptive. The final two rows split the change to values. On Qwen, adding back the component orthogonal to the retained basis restores nearly the full gain. Correcting only the representation inside that basis changes little. The two changes sum in feature space before rounding. Accuracy need not be additive.

As a post hoc check, applying the original-question margin to Fixed on the same Qwen files gives −4.08 points [−7.16, −0.91] holding fits fixed, or [−9.24, 1.09] with fit resampling. The point loss is smaller than five, but neither lower limit clears −5. On MiDashengLM the original change for Fixed is +17.54 [14.86, 20.22], or [8.01, 29.40] with fit resampling. These comparisons cannot alter the two prospective decisions.

Equal weights per name give Wide 41.50% and 64.11%. Omitting the pilot fit gives 40.14% and 62.42%. In the 7,680 original paired trials per model, Wide gains 1,109 and loses 918 on Qwen and gains 2,031 and loses 559 on MiDashengLM. A positive mean change allows many individual regressions.

### Training-free alternatives

The [training-free comparisons](merging.py) implement the local and global bipartite merge rules of [Luo et al.](https://arxiv.org/pdf/2605.25179) with a target of four vectors. The original experiments retain 25% or more of the inputs. Our much stricter budget allows 4 of 256 or 4 of 51. We use valid encoder outputs before the frozen projector, after MiDashengLM groups consecutive frames. In each round an odd token selects its most similar even neighbor by cosine within eight indices in the two parity lists, or across the full list for global matching. Destinations average their selected tokens and themselves. Ties favor the earlier index. We also average four contiguous quarters. Both consecutive and shared quarter positions use independent readbacks. The learned comparison uses the very same encoder call. Rounding on different GPUs can change individual choices relative to the main archives. This is a fresh implementation and a descriptive comparison. [Scores and intervals](merging.json) retain both position conventions.

| Reader | Names | Avg. | Local | Global | Avg. (Q) | Local (Q) | Global (Q) | Learned | Flips |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2-Audio | Familiar | 2.19 | 6.56 | 6.02 | 2.50 | 26.72 | 25.86 | 69.43 | 157 |
| MiDashengLM | Familiar | 19.92 | 48.98 | 50.23 | 28.98 | 55.55 | 55.78 | 72.06 | 155 |
| Qwen2-Audio | Withheld | 0.31 | 3.83 | 3.67 | 3.05 | 17.97 | 18.44 | 40.48 | 0 |
| MiDashengLM | Withheld | 23.13 | 43.67 | 43.59 | 29.69 | 49.84 | 48.28 | 62.73 | 0 |

The first three pooling columns use consecutive positions. Q denotes quarter geometry, with the same timing adjustments as the learned writer. Learned is a same-pass rerun of Fixed on familiar names and Wide on withheld names. Flips count changed A/B decisions among 15,360 after rerunning the learned comparator, including the encoder. On the first cohort both models used different devices from the main confirmation. The paired rates shift by under 0.2 points. We keep the original estimates for that confirmation. On the second cohort the rerun gives identical decisions on both backbones. Even the stronger position convention leaves all three training-free controls below the learned comparator at this extreme compression ratio.

### Earlier human questions on unmodified recordings

The [natural-audio check](human.py) reuses all 80 Clotho-AQA recordings and the 40 exchanges from the earlier study. We run the original Matched and uncompressed references again on the same encoder output as Wide, disable audio access for the new reader and use all 320 binary questions. The earlier comparison also required an advantage over text and exchanging the files. We keep these two checks and the three task criteria. Both conditions in a file exchange stay together in each of 20,000 bootstrap draws. There is no selective retrieval in this follow-up. These data are retrospective and use a different definition of a pair, two opposite answers to distinct questions on one file. [Results](human.json) include changes from rerunning the old references.

| Reader | Matched original | Matched changed | Uncompressed | Text | Swap | Prior | Wide | Wide single |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2-Audio | 65.55 | 15.17 | 63.75 | 20.94 | 29.90 | 26.88 | 63.28 | 79.71 |
| MiDashengLM | 50.39 | 22.84 | 84.69 | 35.78 | 28.44 | 69.84 | 72.24 | 84.77 |

Both readers beat text alone and duration-matched record exchanges. Only MiDashengLM meets all five criteria. Against Matched, Qwen's original-pair change is −2.27 points. Its lower endpoint is −7.32 using the 40 exchanges and −9.51 also resampling fits. This misses the −5 margin. MiDashengLM passes the comparison with Matched while losing 12.45 points [−17.81, −7.11] against uncompressed audio. Its gain over the untrained quarter prior is 2.40 points [−1.35, 6.12]. The untrained prior also meets all five criteria on MiDashengLM in both resampling analyses. Both quoted intervals here also resample fits. These checks do not establish broad retention on natural audio.

For the [ingestion timing](ingestion.py) the start point is one projected BF16 encoder sequence already in host memory. The endpoint is one raw byte string. The fixed version includes the four-bit transform. The compiled version uses the encoder features directly. After eight warmups, interleave the two operations three times per clip on one CPU thread, take a median per clip, then summarize those medians on 128 development clips. Timings exclude audio encoding, file I/O and one-time compilation.

### Original six-fit study on 100 other recordings

The 80 files above became development data. We then [locked the comparison](evidence/natural/lock.json) before testing on 400 binary questions written for 100 different recordings. Each writer still commits to four vectors before seeing any question. On these files Wide reaches 60.27% and 73.25% paired accuracy. In the primary test, a writer adapted to the raw reader's scores reaches 57.00% and 77.38%. Only MiDashengLM passes the primary test.

In a separate supervised comparison, training on 1,888 answers from 472 other files gives **65.52% and 76.06%**. Both readers pass all five task criteria under the original paired six-fit rule. The gain over Wide is clear only for Qwen2-Audio. With ten independent fits the joint task result [fails to replicate](review_study.md). Adding a loss on the teacher's response to exchanged recordings reduces recording-difference error on both readers. Its added value for accuracy is inconclusive. See the [results, caveats and reproduction steps](natural_study.md), [development choices](evidence/natural/development.json) and [test scores](evidence/natural/results.json).

## Replay

Use Python 3.10 with NumPy 2.2.6 from `code/`. The CPU unit test exercises the assignment extremes, all four possible slot orientations on random quartets, both orders including ties, and independent implementations of the paired and crossed bootstrap. The full replay checks the source manifests, all per-fit choices and every reported interval in the four-vector study.

```sh
q=final_event_k4/four_query
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -f restore_scores.py ]; then taskset -c 0-3 python3 -B restore_scores.py; fi
taskset -c 0-3 python3 -B "$q/test_cpu.py"
taskset -c 0-3 python3 -B "$q/replay.py"
taskset -c 0-3 python3 -B "$q/width_replay.py"
taskset -c 0-3 python3 -B "$q/transfer_replay.py"
taskset -c 0-3 python3 -B "$q/human.py"
taskset -c 0-3 python3 -B "$q/natural_sources.py" check
taskset -c 0-3 python3 -B "$q/natural_score_test.py"
taskset -c 0-3 python3 -B "$q/natural_dev.py" check
taskset -c 0-3 python3 -B "$q/natural_label.py" check
taskset -c 0-3 python3 -B "$q/natural_lock.py" check
taskset -c 0-3 python3 -B "$q/natural_replay.py"
taskset -c 0-3 python3 -B "$q/natural_verify.py"
taskset -c 0-3 python3 -B "$q/review_lock.py" check controlled
taskset -c 0-3 python3 -B "$q/review_lock.py" check natural
taskset -c 0-3 python3 -B "$q/review_witness.py"
for stage in review_budget review_cues review_human review_scope review_device review_exact
do
    taskset -c 0-3 python3 -B "$q/$stage.py" complete || exit 1
done
for stage in review_cue_test review_region review_human_test
do
    taskset -c 0-3 python3 -B "$q/$stage.py" --complete || exit 1
done
taskset -c 0-3 python3 -B "$q/review_report.py" check
taskset -c 0-3 python3 -B "$q/review_stability.py" check
taskset -c 0-3 python3 -B "$q/stability_scores.py" complete
taskset -c 0-3 python3 -B "$q/stability_scores.py" audit
taskset -c 0-3 python3 -B "$q/stability_report.py" check
taskset -c 0-3 python3 -B "$q/mix_privacy.py" check
taskset -c 0-3 python3 -B "$q/mix_lock.py" complete
taskset -c 0-3 python3 -B "$q/mix_theory.py" check
taskset -c 0-3 python3 -B "$q/mix_stats.py" check
taskset -c 0-3 python3 -B "$q/mix_natural.py" check
taskset -c 0-3 python3 -B "$q/mix_law.py" check
taskset -c 0-3 python3 -B "$q/mix_test.py" --complete
taskset -c 0-3 python3 -B "$q/mix_report.py" check
taskset -c 0-3 python3 -B "$q/mix_between.py" check
taskset -c 0-3 python3 -B "$q/mix_between_stats.py" check
taskset -c 0-3 python3 -B "$q/mix_blind.py" check
taskset -c 0-3 python3 -B "$q/mix_blind_stats.py" check
taskset -c 0-3 python3 -B "$q/mix_use.py" check
taskset -c 0-3 python3 -B "$q/merging.py"
taskset -c 0-3 python3 -B "$q/prediction_check.py"
```

The [post hoc checks](prediction_check.json) compare the first question’s ground truth with the reader’s own prediction on the 64 earlier FSD50K quartets. For each model and assignment, read the same memory for the original and two cross-slot prompts separately. Use the same fit and layout, then deliberately reverse the second layout. Each of the 6,144 response grids supplies four comparisons. Resample quartets and fits as in the original study. Under Oppose, follow-up predictions match the original prediction 90.54% of the time on Qwen and 80.55% on MiDashengLM. The negative signed score counts inverted grids relative to the first true label. The second set of checks on the 80 withheld-name quartets requires both layouts correct, ranks positive against negative recordings by the yes-minus-no score in each layout with ties worth half, and excludes entire quartets containing each name in turn. All use existing scores. These diagnostics do not change either prospective decision.

See [the exact selection and tests](PLAN.md). The local directory `build/` holds temporary files including waveforms, feature packets, unreleased checkpoints, logs and raw four-vector records. It can be omitted when replaying saved results.

<details>
<summary>Retrain and collect new scores in a separate working copy</summary>

A GPU run requires the original [pinned model revisions](../coupling/fit_design.json), local model environments and the [earlier feature caches](https://github.com/JianBin0218/mai-final/blob/1fc8c796fedbadca089951f61eb511815012f3fd/final_event_k4/paper/reuse/REPLAY.md). In particular, keep the 192 training and 128 development tensors in `final_event_k4/cache/reuse/features/{model}/{train,dev}`, plus the historical familiar and unseen four-bit records in `final_event_k4/cache/reuse/records/{model}`. Point `EXTRA_ESC_DIR` at the ESC-50 audio directory. The [source list](training_sources.json) fixes the Git blob and class of each additional source. The [decoded audio digests](training_pcm.json) add 671 distinct fingerprints to the 5,309 preexisting entries. The [parent list](evidence/parents.json) fixes each FSD50K source before downloading the new audio. The public score replay above needs none of these waveforms or model installations.

Run the following from `code/` in a working copy with an empty `four_query/build`. The last stage writes a new copy of the evidence. Keep the published results separately. The launcher holds one lock across the model process, checks the account's other GPU jobs and exposes a single physical card. The code below uses Bash.

```bash
set -euo pipefail
q=final_event_k4/four_query
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
research_python() { taskset -c 0-3 .venv/bin/python -B "$@"; }
reader_job() { research_python "$q/launch.py" "$@"; }

research_python "$q/expand.py" --render --varied
reader_job pack qwen,dasheng
reader_job screen qwen,dasheng frame
schedule=(--extra --epochs 6 --lr 0.0004 --bias-lr 0.004 --batch 24)
reader_job screen qwen,dasheng wider "${schedule[@]}"
reader_job screen qwen,dasheng varied "${schedule[@]}" --varied --check-cues
research_python "$q/selection.py" qwen dasheng
for m in qwen dasheng; do
    reader_job replicate "$m" fixed
    research_python "$q/serialize.py" "$m" dev --arms fixed
    reader_job timing "$m"
    reader_job trials "$m" dev --arms fixed
done
research_python "$q/screen_result.py"
research_python -c 'import json; assert json.load(open("final_event_k4/four_query/build/screen.json"))["advance"]'

research_python "$q/new_audio.py" --download --render
for m in qwen dasheng; do
    reader_job fresh_encode "$m"
    reader_job replicate "$m" current repeat prior alternate
    research_python "$q/serialize.py" "$m" dev fresh familiar unseen
    reader_job trials "$m" dev fresh familiar unseen
    reader_job trials "$m" dev fresh familiar unseen --arms current
    research_python "$q/collate.py" "$m"
    research_python "$q/check_records.py" "$m" dev fresh familiar unseen
done
research_python "$q/replay.py" --out "$q/results.json"
research_python "$q/ingestion.py" --measure
for m in qwen dasheng; do
    reader_job width_trials "$m" write fresh unseen
    reader_job width_trials "$m" read fresh unseen
done
research_python "$q/width_replay.py" --initial
if PYTHONPATH="$q" research_python -c 'import width_replay as w; raise SystemExit(0 if w.run(True)["follow"] else 1)'; then
    for m in qwen dasheng; do
        reader_job width_trials "$m" write repeat novel
        reader_job width_trials "$m" read repeat novel
    done
fi
research_python "$q/width_replay.py" --out "$q/width.json"
research_python "$q/transfer_audio.py" --download --render
for m in qwen dasheng; do
    reader_job width_trials "$m" write transfer human merging
    reader_job width_trials "$m" read transfer human merging
done
for name in transfer_replay human merging; do
    research_python "$q/$name.py" --out "$q/${name%_replay}.json"
done
```

For the two historical transfer cohorts keep the corresponding files at the paths in `reuse/reserve_waves.json`. The human check expects the original 80 clips listed in `reuse/field.json`. The two prospective sets come from the FSD50K files explicitly listed in their manifests. Reconstructing the full selection pool instead of reading the selected list additionally needs the earlier pinned FSD50K metadata.

The optional [record check](check_records.py) rebuilds each of the 6,144 individual files per backbone from its original Frame bytes on CPU using the exported weights. It tests the concatenated digests against exactly the bytes sent to the reader. A newly trained model or different device can change BF16 scores and some A/B decisions. The stored tables always use the decisions after folding the writer, serializing the vectors and reloading them. The separate single-question audit sends one sequence per call. The paired metric gives credit only if both sides of the sound change are correct in the same option order. It never takes the more favorable order.

</details>

<details>
<summary>Reconstruct the follow-up in a separate experiment directory</summary>

The numerical replay above needs neither audio nor model weights from outside the repository. A new GPU run also needs the pinned base models and the historical caches from the preceding recipes, including the [natural fitting and ingestion stages](natural_study.md). Original selector checkpoints and their development logs, the PCA state, the full- and cropped-duration training mixtures, the 32 development groups, and the natural support and original-test features are required. Set `ESC50_AUDIO_DIR` if the original ESC-50 WAVs are outside the original layout. The `expand.py --sample-files` and `expand.py --smoke` modes support a partial installation.

Use a separate copy. Retain the published archive for CPU replay. Start the new copy's `evidence/review` with only `train-wider.json` and `train-varied.json` from that archive, and start with no `build/review` outputs or previous `review_*` training directories. The scripts verify upstream input digests and refuse to overwrite a different recorded result. Do not mix an old checkpoint with a changed protocol. The original experiments ran from the project root on one physical GPU at a time, with CPU affinity 0–3. The launcher selects one suitable GPU, holds the account lock and runs the listed readers sequentially.

~~~bash
set -euo pipefail
q=final_event_k4/four_query
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
review_python() { taskset -c 0-3 .venv/bin/python -B "$@"; }
review_model() { review_python "$q/launch.py" "$@"; }

review_python "$q/review_sources.py" select audio
review_model budget_audio qwen,dasheng
BUDGET_MICRO=24 REUSE_POOL_MIB=33500 review_model budget_train qwen,dasheng all
REUSE_POOL_MIB=30200 review_model review_fits qwen,dasheng cued
review_python "$q/review_lock.py" lock controlled
review_python "$q/review_budget.py" complete
review_model review_infer qwen,dasheng controlled ingest
review_model review_infer qwen,dasheng controlled read
review_python "$q/review_cues.py" complete

REUSE_POOL_MIB=30200 review_model review_fits qwen,dasheng reference wide lab
review_python "$q/review_lock.py" lock natural
review_model review_infer qwen,dasheng natural ingest
review_model review_infer qwen,dasheng natural read
review_python "$q/review_human.py" complete
review_python "$q/review_scope.py" complete
REUSE_POOL_MIB=29500 review_python "$q/review_device.py" run
review_python "$q/review_device.py" complete
review_python "$q/review_exact.py" complete
review_python "$q/review_witness.py"
review_python "$q/review_report.py" write
~~~

The optional second retrieval in `review_device.py run` requires the A6000 used in the six-fit study and the serialized natural records from the preceding run. It restricts the existing launcher's hardware candidates to that device family, keeping the shared account lock, memory check and all-device process check. The archived-score command `review_device.py complete` only requires CPU.

### Reconstructing the additional Qwen sample

[Training stability](stability.md) was planned after we observed the original ten-fit results. The separate [per-fit report](stability_results.md) gives all 30 runs in each family, training flags, the original estimates and a single-retry calculation. The full CPU replay above checks the new evidence without acoustic data.

For regeneration on a single A6000 use the prepared acoustic inputs, reference encoders, training support and local model files described above. This separate study binds the exact published ten-fit outputs and natural lock. Keep those files in a dedicated copy, including the original training entries. Start from an empty `evidence/review/stability` directory and a fresh build area for the extra seeds. Omit only the later `reference-31xx`, `wide-41xx` and `lab-41xx` outputs from the copy. Each stage checks the preceding digest. An independent reconstruction with different checksums is a different study.

~~~sh
REUSE_POOL_MIB=30200
export REUSE_POOL_MIB
review_python "$q/review_stability.py" plan
review_python "$q/review_stability.py" run train
review_python "$q/review_stability.py" lock
review_python "$q/review_stability.py" run ingest
review_python "$q/review_stability.py" run read
review_python "$q/stability_scores.py" complete
review_python "$q/stability_scores.py" audit
review_python "$q/stability_report.py" write
~~~

A reconstruction yields new timings, feature digests and locks. Numerical differences can also arise from BF16 kernels, model-library versions, batching and device-dependent initialization. The matched-exposure writer batches equal-length prefixes and keeps the original loss, token parameters and calibration rule. Compare each reader's `vectorization.json` with the archived single-example implementation. The exact receipt applies to replay from the original logits. No official Clotho-AQA test answers enter the follow-up.

</details>

### Reconstructing the mixed-writer test

Use the original review inputs and immutable checkpoints for Matched+, Cued and Fixed. Keep the frozen encoder caches for the varied training set, development set and 100 natural files. The 20 stress files come from the review study. The [protocol](mix_protocol.md) and [complementary bound](mix_frontier.md) describe training and selection. Use the same working directory layout and single-device launcher as above. In a separate reproduction copy, start `evidence/mix` with the published `parents.json`, `waves.json`, `design.json`, `theory.json` and both readers' `init-*` files. Start without a previous `build/mix` directory. Initialization hashes must equal Matched+ for every seed. Reusing those tensors avoids hardware-dependent reinitialization. The audio command retrieves the listed IDs and verifies the manifest before training.

~~~bash
set -euo pipefail
q=final_event_k4/four_query
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mix_python() { taskset -c 0-3 .venv/bin/python -B "$@"; }
mix_model() { mix_python "$q/launch.py" "$@"; }
mix_python "$q/mix_sources.py" audio
mix_python "$q/mix_design.py"
mix_python "$q/mix_test.py"
REUSE_POOL_MIB=33500 mix_model mix_fit qwen,dasheng pilot
REUSE_POOL_MIB=33500 mix_model mix_fit qwen,dasheng replicate
mix_python "$q/mix_between.py" design
REUSE_POOL_MIB=33500 mix_model mix_between_fit dasheng,qwen
mix_python "$q/mix_blind.py" design
REUSE_POOL_MIB=33500 mix_model mix_blind_fit qwen,dasheng
mix_python "$q/mix_privacy.py" scrub
mix_python "$q/mix_lock.py" lock
mix_python "$q/mix_between.py" lock
mix_python "$q/mix_blind.py" lock
REUSE_POOL_MIB=33500 mix_model mix_blind_infer qwen,dasheng write
REUSE_POOL_MIB=31200 mix_model mix_blind_infer qwen,dasheng read
mix_python "$q/mix_lock.py" complete
mix_python "$q/mix_stats.py" save
mix_python "$q/mix_natural.py" save
mix_python "$q/mix_law.py" save
mix_python "$q/mix_test.py" --complete --files
mix_python "$q/mix_report.py" save
mix_python "$q/mix_between_stats.py" save --files
mix_python "$q/mix_blind_stats.py" save --files
mix_python "$q/mix_use.py" save
~~~

The [secondary analysis](mix_between.md) adds three development fractions. It requires reproducing the two motivating Qwen development rates exactly. If either differs, keep the published analysis for replay and run the seven-point study alone by omitting the `mix_between*` and `mix_blind*` commands and using `mix_infer` for both inference stages. The [no-stem control](mix_blind.md) binds its test to both earlier locks. The combined driver invokes the original evaluator for every primary condition, evaluates the finer choice only if it changes, then scores Omit and Blind+ with the same acoustic features.

The two inference stages run in separate processes. The reading stage checks each file's length and SHA-256 digest and disables access through the model's audio loader. The optional local byte audit requires the actual records, which are excluded from distribution. Scores, per-fit traces, byte counts and hashes support the offline replay. A new fit can have a different trace, elapsed time or device stamp. The metadata records a hash of each device identifier before computing the new lock for that reproduction.
