# Four-vector memory on natural recordings

How much of a reader's response to the sound can a fixed memory keep? For the same human question, replace its recording with a duration-matched one. A frozen model may change its answer. In training, a four-vector writer can try to match either the original scores on both recordings or, more strongly, the change between them. These are distinct from the task of answering accurately. The evaluation measures all three.

The [paper](../paper/four/report.pdf) now includes this test in Table 3 and Appendix G. The [previous version](https://github.com/JianBin0218/mai-final/blob/448bf839f202d706fc8c0aec0345ed599c2c9ab4/final_event_k4/paper/four/report.pdf) used an 80-recording retrospective sample that now serves as development data. The held-out sample has 100 other recordings, 100 uploaders and 400 binary questions. It uses the public train and validation annotations of [Clotho-AQA](https://zenodo.org/records/6473207). It is an internal test of generalization to recordings. No claim is made about the readers' pretraining exposure. The study includes no new synthetic sound names.

[Selection and training rationale](natural_design.md) · [Decision rules](natural_protocol.md) · [Secondary experiment with labels](natural_supervision.md) · [Sampling commit](https://github.com/JianBin0218/mai-final/commit/46b33f86c9cd33c167b05ed8dc25a86afb11f75c) · [Training commit](https://github.com/JianBin0218/mai-final/commit/41eb02cff27d2b99ad2f96fcb7cc5a9b5e696761) · [Scoring commit](https://github.com/JianBin0218/mai-final/commit/160faf7b4f7125e1177d0b47d5c91970cd882bdd)

[Frozen evaluation](https://github.com/JianBin0218/mai-final/commit/e9baab822faeae7668c9ab47de37112585ceb367) · [Settings and digests](evidence/natural/lock.json) · [All comparisons](evidence/natural/results.json)

## Test results

**Training on human answers passed the task criteria on both readers.** The original teacher-only test passed on MiDashengLM alone. Adding the teacher's change in score to the human-answer loss improved how closely both writers tracked that change, with inconclusive effects on answer accuracy.

The [test archive](https://github.com/JianBin0218/mai-final/commit/f3f434123dd3aee15c5a71c2f20cb4ce2e52b7dd) follows the [lock](https://github.com/JianBin0218/mai-final/commit/e9baab822faeae7668c9ab47de37112585ceb367). We read stored bytes in a fresh process on an RTX A6000. CPU reconstruction matched all 7,400 records byte for byte. A second calculation from A/B scores reproduced 1,074 estimates per reader and both sets of intervals.

Each pair has one positive and one negative question about the same recording. Both answers must be correct in the same layout, in two separate calls. The unit of inference is the recording with its exchange partner. The table shows percentages and changes in percentage points. Its pointwise 95% intervals resample 50 whole exchanges and six fits in 20,000 draws. The original question-conditioned **Matched** baseline scores 64.90% and 51.06% when written for the right question, falling to 12.95% and 22.88% with a different first question. For all methods below, original and follow-up accuracies are equal by construction.

| Reader | Method | Both correct | Change from Wide | Change from Matched original | All five criteria |
|---|---|---:|---:|---:|:---:|
| Qwen2-Audio | Wide | 60.27% | — | −4.63 [−10.08, +1.13] | No |
| | Diff | 57.00% | −3.27 [−7.08, +0.42] | −7.90 [−13.65, −2.13] | No |
| | Lab | 65.52% | +5.25 [+0.75, +9.73] | +0.63 [−4.58, +5.77] | Yes |
| | Lab+Δ | 66.15% | +5.88 [+1.50, +10.15] | +1.25 [−4.54, +7.15] | Yes |
| MiDashengLM | Wide | 73.25% | — | +22.19 [+13.85, +30.88] | Yes |
| | Diff | 77.38% | +4.13 [+0.19, +8.21] | +26.31 [+18.13, +34.90] | Yes |
| | Lab | 76.06% | +2.81 [−1.35, +7.27] | +25.00 [+17.17, +33.38] | Yes |
| | Lab+Δ | 76.98% | +3.73 [−0.71, +8.31] | +25.92 [+18.06, +34.31] | Yes |

For a pass we require the lower bounds to show a positive gain over Matched on follow-ups, at most a five-point loss on originals, single-answer accuracy above 50% and positive paired gains over text alone and exchanged recordings. We check both exchange-only and exchange-plus-fit intervals. On Qwen the Lab retention bound clears the margin by only 0.42 points. Numbers here and in the paper round halfway values away from zero. The command-line preview rounds exact ties to even.

**Primary comparison.** Diff beats both Wide and the untrained quarter prior on MiDashengLM. Its advantage over Spread there is +2.85 [−1.21, +7.25] points. Reweighting response matching itself gives no clear improvement over ordinary Fit on either reader. The two changes in accuracy are 0.00 [−2.38, +2.19] and −0.17 [−2.06, +2.08] points, in Qwen and MiDashengLM order. The two intervals for the change in recording-difference error also include zero. Diff gives more false positive answers on Qwen than Wide, 32.75% versus 18.67% of negatives.

**Secondary comparison.** Both labelled methods beat Wide on Qwen. Only Lab+Δ there also clears all three simple controls. The crucial comparison for the extra teacher term is Lab+Δ minus Lab. Mean squared error of half the change in logit margin falls by 0.25 [0.15, 0.36] on Qwen and 3.53 [2.53, 4.64] on MiDashengLM. Accuracy changes by +0.63 [−2.42, +3.52] and +0.92 [−2.50, +4.46] points. Neither the superiority of the extra teacher term on accuracy nor an improvement over Wide on both readers is established.

**Full audio.** The raw reader scores 62.38% and 81.00%, rising to 68.00% on Qwen and changing to 80.63% on MiDashengLM after shifting the yes margin on development. Lab's differences from the unmodified raw reader are +3.15 [−0.75, +7.15] and −4.94 [−9.00, −1.19] points. A five-point margin against the full recording is supported only on Qwen. Retention against Matched has a different reference.

**Uploader sensitivity.** On the 49 stricter uploaders, Lab minus Wide is +6.97 [+0.17, +13.13] and +0.47 [−4.43, +5.38] points. Restricting further to the 24 intact exchanges gives +7.12 [+0.22, +13.50] and +0.56 [−4.51, +5.56]. On these 24 exchanges MiDashengLM's primary Diff gain over Wide is +2.00 [−2.21, +6.16]. Its positive full-sample result is sensitive to the narrower sample.

## What was selected before the new test

We chose **Diff** on both readers. The [preserved development calculations](evidence/natural/development.json) average six matched fits with equal weight per reader. The mean paired accuracy was 68.98% for Diff and 67.54% for Fit. The original labels on the 472 support files were absent from both losses. Fit matches the two raw margins with equal squared error. Diff reduces the weight of their common error to one quarter. Both objectives have the same optimum if the writer can reproduce all margins exactly.

| Reader on the 80 development files | Prior study Wide | Fit | Diff | Shared stopping epoch | Fits on which Diff beat Fit |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | 63.28% | 58.10% | 60.23% | 2 | 6 of 6 |
| MiDashengLM | 72.24% | 76.98% | 77.73% | 4 | 4 of 6 |

The Qwen pilot's high false-positive rate motivated [the separate label comparison](https://github.com/JianBin0218/mai-final/commit/4d5e258642dc188e6285c9c92db70f6e159def1e). It uses 1,888 human answers on the same files. Lab optimizes class-balanced logistic loss. Lab+Δ adds the error of the signed recording difference and leaves the common teacher score unconstrained. An exchanged file can also contain the queried event, so we never give it a negative label by construction. The [primary decision](https://github.com/JianBin0218/mai-final/commit/3400eee53cb2681919bba5ae655494f53a5af1a7) excludes both labelled arms.

On the same development files, the [label comparison](evidence/natural/supervised.json) selected epoch 4 on Qwen2-Audio and epoch 1 on MiDashengLM for both variants. The six-fit means were 68.31% and 71.93% for Lab and Lab+Δ on Qwen2-Audio, 75.00% and 75.76% on MiDashengLM. Three interrupted training processes left completed fits intact. We restarted incomplete fits from their original seed. Both arms of the Qwen2-Audio supervised pair for seed 23 ran on an RTX 6000 Ada. All other adaptation fits used an RTX A6000. We checked that each matched comparison used the same GPU type and software per seed.

Two controls use the existing Wide writer. Cal shifts its yes-minus-no margin by 0 on Qwen2-Audio and +0.75 on MiDashengLM. Spread adjusts the four vectors toward the dispersion of their original frames and uses a shared time span of 128 and 51 positions, respectively. The latter settings won the ten-way pilot on fit 17. The prior results on an RTX 6000 Ada and the replay on an RTX A6000 differed on 7 and 2 out of 640 Wide decisions for this fit. Development comparisons with the earlier Wide are descriptive. The new test recomputes all methods on the same device per reader.

## Relation to prior work

[Ba and Caruana](https://proceedings.neurips.cc/paper_files/paper/2014/file/b0c355a9dedccb50e5537e8f2e3f0810-Paper.pdf) trained a student by regression on pre-softmax scores. [Relational Knowledge Distillation](https://arxiv.org/abs/1904.05068) transfers distances and angles between examples, and [DIST](https://proceedings.neurips.cc/paper_files/paper/2022/file/da669dfd3c36c93905a17ddba01eef06-Paper-Conference.pdf) matches correlations of predictions across classes and instances. These precedents limit any general novelty claim about response matching or relations.

In audio, [AudioScorer](https://arxiv.org/abs/2610.26258) learns to rank acoustic tokens given the question, and [Ivry](https://arxiv.org/abs/2605.06631) audits the effect of audio compression on different families of questions. Here the recording must be stored before **any** question arrives. We vary only the recording in a matched pair, study the signed change of one frozen reader's binary margin, and train only the four-vector writer. We evaluate how well it preserves the change and whether it answers human questions more accurately at the same storage and read budget. A simple failure illustrates the distinction. Adding a sufficiently large positive constant to every yes-minus-no margin preserves every difference between recordings. The model then answers yes to every question and scores zero on opposite-label pairs.

## What is independent

The training, development and evaluation groups have 472, 80 and 100 distinct uploaders respectively, with no identified uploader crossing these groups. Of the 400 held-out questions, 89 have exact text matches in the 472-recording adaptation set or 80-recording development set. In the new test, 51 uploaders also contributed different recordings to other earlier assessment inventories. The [protocol](natural_protocol.md) specifies two sensitivity subsets.

The [selection audit](natural_sources.py) checks IDs, filenames and 6,620 previous native PCM fingerprints. An additional [waveform diagnostic](natural_overlap.py) found zero exact collisions involving a target after mono 16 kHz resampling of 1,209 inputs. It also screened 115,850 pairings for time-shifted copies over at least eight seconds. With 512 Hz sampling and local level normalization the strongest target/support correlation was 0.845. Both recordings contained a strong 120 Hz tone. Filtering below 350 Hz in the original 16 kHz inputs reduced the peak to 0.010. The [stored diagnostic](evidence/natural/overlap.json) checks the strongest low-frequency match per collection again at higher frequencies. It cannot rule out every near-duplicate or shared sound source. No sample was changed as a result.

## What is stored

We release scores, recording manifests, fitted pooling weights, stop decisions and file hashes. Each recording has 37 alternative files in the experiment, one for the quarter prior and six fits for each of Wide, Spread, Fit, Diff, Lab and Lab+Δ. A deployment stores one of those files. All four-position policies read a single 32 KiB Qwen2-Audio or 28 KiB MiDashengLM record per request. They use two separate requests to test the two answer orders. Cal reuses the logits of the unshifted arm. Raw uses all encoder frames and Text uses no acoustic input. Matched is the original comparator written with a question.

## Execution

Run commands from the repository root. The CPU checks of the manifests and scoring logic require the study's Python environment and no model weights. Raw waveform regeneration needs the pinned Clotho-AQA files and prior local inventories.

~~~sh
q=final_event_k4/four_query
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 0-3 python3 -B "$q/natural_sources.py" check
taskset -c 0-3 python3 -B "$q/natural_score_test.py"
taskset -c 0-3 python3 -B "$q/natural_dev.py" check
taskset -c 0-3 python3 -B "$q/natural_label.py" check
taskset -c 0-3 python3 -B "$q/natural_lock.py" check
taskset -c 0-3 python3 -B "$q/natural_replay.py"
taskset -c 0-3 python3 -B "$q/natural_verify.py"
~~~

The local [single-card launcher](launch.py) runs each reader in sequence. GPU experiments require the pinned readers, adapters, previous development files and local caches. For an independent GPU run, use an isolated worktree with the supervised extension installed and separate output directories. Start before the teacher, development and test scores are committed. Preserve the selected data and the original worktree. BF16 rounding can change a small number of choices across GPUs and batch shapes. The comparison redoes the references and all alternatives on the same card within each reader.

1. Reconstruct and verify waveforms with `natural_sources.py extract`. The additional `natural_overlap.py` audit also requires the three earlier human-audio collections. No audio file is distributed.
2. The launch targets `natural_pilot dasheng,qwen` and `natural_train qwen,dasheng pilot` run the simple screen and the two equal-budget fits. Each is an argument list to `taskset -c 0-3 python3 -B "$q/launch.py"`. Look only at the development recordings.
3. Use `natural_train qwen,dasheng replicate` with the same launcher for the other five matched seeds per reader. The CPU program `natural_dev.py export` preserves stopping evidence and selected writers. The separate `natural_label.py project` extracts training labels for the secondary comparison. Launch `natural_supervised qwen,dasheng all` and run `natural_label.py export` to retain those fits. On this server the launch target `natural_replicate dasheng,qwen` combines the two GPU stages of step 3 in that order for each reader. It avoids reloading frozen weights and opens the label projection only after the primary fits are complete for that reader. `natural_lock.py freeze` binds the weights, data, code, decision rules and model revisions before evaluation.
4. The launch target `natural_eval qwen,dasheng both` keeps one GPU lease while replacing the ingestion process with a separate reader. The CPU program `natural_eval.py MODEL rebuild` regenerates the records from local cached BF16 features. `natural_replay.py` computes the grouped and crossed intervals from archived A/B logits. A [standalone NumPy calculation](natural_verify.py) enumerates every allowable question triple and checks both resampling intervals from the A/B scores. Optional checks of gradients and the file interface use PyTorch on CPU in `natural_unit.py`, `natural_label_test.py` and `natural_io_test.py`.
