# Four-vector memory on natural recordings

How much of a reader's response to the sound can a fixed memory keep? For the same human question, replace its recording with a duration-matched one. A frozen model may change its answer. In training, a four-vector writer can try to match either the original scores on both recordings or, more strongly, the change between them. These are distinct from the task of answering accurately. The evaluation measures all three.

This study extends the [reviewed paper](../paper/four/report.pdf). Its 80-recording retrospective sample is now development data. The held-out sample has 100 other recordings, 100 uploaders and 400 binary questions. It uses the public train and validation annotations of [Clotho-AQA](https://zenodo.org/records/6473207). It is an internal test of generalization to recordings. No claim is made about the readers' pretraining exposure. The study includes no new synthetic sound names.

[Selection and training rationale](natural_design.md) · [Decision rules](natural_protocol.md) · [Secondary experiment with labels](natural_supervision.md) · [Sampling commit](https://github.com/JianBin0218/mai-final/commit/46b33f86c9cd33c167b05ed8dc25a86afb11f75c) · [Training commit](https://github.com/JianBin0218/mai-final/commit/41eb02cff27d2b99ad2f96fcb7cc5a9b5e696761) · [Scoring commit](https://github.com/JianBin0218/mai-final/commit/160faf7b4f7125e1177d0b47d5c91970cd882bdd)

## Relation to prior work

[Ba and Caruana](https://proceedings.neurips.cc/paper_files/paper/2014/file/b0c355a9dedccb50e5537e8f2e3f0810-Paper.pdf) trained a student by regression on pre-softmax scores. [Relational Knowledge Distillation](https://arxiv.org/abs/1904.05068) transfers distances and angles between examples, and [DIST](https://proceedings.neurips.cc/paper_files/paper/2022/file/da669dfd3c36c93905a17ddba01eef06-Paper-Conference.pdf) matches correlations of predictions across classes and instances. These precedents limit any general novelty claim about response matching or relations.

In audio, [AudioScorer](https://arxiv.org/abs/2610.26258) learns to rank acoustic tokens given the question, and [Ivry](https://arxiv.org/abs/2605.06631) audits the effect of audio compression on different families of questions. Here the recording must be stored before **any** question arrives. We vary only the recording in a matched pair, study the signed change of one frozen reader's binary margin, and train only the four-vector writer. We evaluate how well it preserves the change and whether it answers human questions more accurately at the same storage and read budget. A simple failure illustrates the distinction. Adding a sufficiently large positive constant to every yes-minus-no margin preserves every difference between recordings. The model then answers yes to every question and scores zero on opposite-label pairs.

## What is independent

The training, development and evaluation groups have 472, 80 and 100 distinct uploaders respectively, with no identified uploader crossing these groups. Of the 400 held-out questions, 89 have exact text matches in the 472-recording adaptation set or 80-recording development set. In the new test, 51 uploaders also contributed different recordings to other earlier assessment inventories. The [protocol](natural_protocol.md) specifies two sensitivity subsets.

The [selection audit](natural_sources.py) checks IDs, filenames and 6,620 previous native PCM fingerprints. An additional [waveform diagnostic](natural_overlap.py) found zero exact collisions involving a target after mono 16 kHz resampling of 1,209 inputs. It also screened 115,850 pairings for time-shifted copies over at least eight seconds. With 512 Hz sampling and local level normalization the strongest target/support correlation was 0.845. Both recordings contained a strong 120 Hz tone. Filtering below 350 Hz in the original 16 kHz inputs reduced the peak to 0.010. The [stored diagnostic](evidence/natural/overlap.json) checks the strongest low-frequency match per collection again at higher frequencies. It cannot rule out every near-duplicate or shared sound source. No sample was changed as a result.

## Execution

Run commands from the repository root. The CPU checks of the manifests and scoring logic require the study's Python environment and no model weights. Raw waveform regeneration needs the pinned Clotho-AQA files and prior local inventories.

~~~sh
q=final_event_k4/four_query
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 0-3 python3 -B "$q/natural_sources.py" check
taskset -c 0-3 python3 -B "$q/natural_score_test.py"
taskset -c 0-3 python3 -B "$q/natural_dev.py" baseline
~~~

The local [single-card launcher](launch.py) runs each reader in sequence. GPU experiments require the pinned readers, adapters, previous development files and local caches. For an independent GPU run, use an isolated worktree with the supervised extension installed and separate output directories. Start before the teacher, development and test scores are committed. Preserve the selected data and the original worktree. BF16 rounding can change a small number of choices across GPUs and batch shapes. The comparison redoes the references and all alternatives on the same card within each reader.

1. Reconstruct and verify waveforms with `natural_sources.py extract`. The additional `natural_overlap.py` audit also requires the three earlier human-audio collections. No audio file is distributed.
2. The launch targets `natural_pilot dasheng,qwen` and `natural_train qwen,dasheng pilot` run the simple screen and the two equal-budget fits. Each is an argument list to `taskset -c 0-3 python3 -B "$q/launch.py"`. Look only at the development recordings.
3. Use `natural_train qwen,dasheng replicate` with the same launcher for the other five matched seeds per reader. The CPU program `natural_dev.py export` preserves stopping evidence and selected writers. The separate `natural_label.py project` extracts training labels for the secondary comparison. Launch `natural_supervised qwen,dasheng all` and run `natural_label.py export` to retain those fits. On this server the launch target `natural_replicate dasheng,qwen` combines the two GPU stages of step 3 in that order for each reader. It avoids reloading frozen weights and opens the label projection only after the primary fits are complete for that reader. `natural_lock.py freeze` binds the weights, data, code, decision rules and model revisions before evaluation.
4. The launch target `natural_eval qwen,dasheng both` keeps one GPU lease while replacing the ingestion process with a separate reader. The CPU program `natural_eval.py MODEL rebuild` regenerates the records from local cached BF16 features. `natural_replay.py` computes the grouped and crossed intervals from archived A/B logits. These results have a separate provenance from the reviewed course ZIP.
