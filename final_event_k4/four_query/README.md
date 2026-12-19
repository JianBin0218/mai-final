# Four acoustic inputs per question

The [earlier course paper](../paper/submission/report.pdf) tested whether an audio memory that costs the same as four BF16 vectors can support follow-up questions. It worked with 256 or 51 acoustic inputs to a frozen model. The shorter choices on familiar names were 128 and eight. The original four-position versions lost too many original answers.

Here the constraint applies twice. Store exactly 32 KiB on Qwen2-Audio or 28 KiB on MiDashengLM. For each question give the language model four acoustic embeddings in one call. The memory may use features of the recording at ingestion. It has no access to the question at that time.

[Development plan and decision criteria](PLAN.md) · [First source list](evidence/parents.json) · [Withheld-name protocol](TRANSFER.md) · [Single-record interface](record.py) · [CPU tests](test_cpu.py)

## Fresh recordings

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

### Human questions on 100 other recordings

The 80 files above became development data. We then [locked the comparison](evidence/natural/lock.json) before testing on 400 binary questions written for 100 different recordings. Each writer still commits to four vectors before seeing any question. On these files Wide reaches 60.27% and 73.25% paired accuracy. In the primary test, a writer adapted to the raw reader's scores reaches 57.00% and 77.38%. Only MiDashengLM passes the primary test.

In a separate supervised comparison, training on 1,888 answers from 472 other files gives **65.52% and 76.06%**. Both readers pass all five task criteria. The gain over Wide is clear only for Qwen2-Audio. Adding a loss on the teacher's response to exchanged recordings reduces recording-difference error on both readers. Its added value for accuracy is inconclusive. See the [results, caveats and reproduction steps](natural_study.md), [development choices](evidence/natural/development.json) and [test scores](evidence/natural/results.json).

## Replay

Use Python 3.10 with NumPy 2.2.6 from the repository root. The CPU unit test exercises the assignment extremes, all four possible slot orientations on random quartets, both orders including ties, and independent implementations of the paired and crossed bootstrap. The full replay checks the source manifests, all per-fit choices and every reported interval in the four-vector study.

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
taskset -c 0-3 python3 -B "$q/merging.py"
taskset -c 0-3 python3 -B "$q/prediction_check.py"
```

The [post hoc checks](prediction_check.json) compare the first question’s ground truth with the reader’s own prediction on the 64 earlier FSD50K quartets. For each model and assignment, read the same memory for the original and two cross-slot prompts separately. Use the same fit and layout, then deliberately reverse the second layout. Each of the 6,144 response grids supplies four comparisons. Resample quartets and fits as in the original study. Under Oppose, follow-up predictions match the original prediction 90.54% of the time on Qwen and 80.55% on MiDashengLM. The negative signed score counts inverted grids relative to the first true label. The second set of checks on the 80 withheld-name quartets requires both layouts correct, ranks positive against negative recordings by the yes-minus-no score in each layout with ties worth half, and excludes entire quartets containing each name in turn. All use existing scores. These diagnostics do not change either prospective decision.

See [the exact selection and tests](PLAN.md). The local directory `build/` holds temporary files including waveforms, feature packets, unreleased checkpoints, logs and raw four-vector records. It can be omitted when replaying saved results.

<details>
<summary>Retrain and collect new scores in a separate working copy</summary>

A GPU run requires the original [pinned model revisions](../coupling/fit_design.json), local model environments and the [earlier feature caches](../paper/reuse/REPLAY.md). In particular, keep the 192 training and 128 development tensors in `final_event_k4/cache/reuse/features/{model}/{train,dev}`, plus the historical familiar and unseen four-bit records in `final_event_k4/cache/reuse/records/{model}`. Point `EXTRA_ESC_DIR` at the ESC-50 audio directory. The [source list](training_sources.json) fixes the Git blob and class of each additional source. The [decoded audio digests](training_pcm.json) add 671 distinct fingerprints to the 5,309 preexisting entries. The [parent list](evidence/parents.json) fixes each FSD50K source before downloading the new audio. The public score replay above needs none of these waveforms or model installations.

Run the following from the repository root in a working copy with an empty `four_query/build`. The last stage writes a new copy of the evidence. Keep the published results separately. The launcher holds one lock across the model process, checks the account's other GPU jobs and exposes a single physical card. The code below uses Bash.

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
