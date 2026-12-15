# When to Bind a Question to Audio Memory

[Course paper · 17 pages](paper/submission/report.pdf) · [Build and package](paper/submission/README.md) · [Technical report · 56 pages](paper/reuse/reuse.pdf) · [A0 poster](paper/reuse/poster.pdf) · [Interactive examples](paper/reuse/explorer.html) · [CPU replay](paper/reuse/REPLAY.md) · [中文成果](reuse/README.md) · [展示講稿](paper/reuse/PRESENTATION.md)

The [course paper](paper/submission/report.pdf) contains the full argument with eight main pages, two reference pages and seven selected appendix pages. The training intervention below explains the failure. The [new study](paper/reuse/README.md) stores the acoustic evidence before any question and delays the decision until retrieval. The same byte allocation allows two frozen models to answer both sides of a source substitution with a new question. On familiar names the respective rates rise from 6.78% to 65.74% and 5.40% to 69.69%. [A second code](reuse/FOLLOWUP.md) addresses a loss on Qwen's withheld names. The [reader](reuse/INTERFACE.md) can also read a literal half-file, request more on demand or keep bytes while preserving independent replies. The working input sequence is longer than four acoustic positions.

Start with the [bilingual tour](paper/reuse/tour/start.html). The [complete empirical bootstrap](paper/reuse/tour/EXACT.md) independently checks the primary decision from saved answers. See [the evidence by claim](paper/reuse/REPLAY.md#how-to-check-a-claim), [course release verification](paper/submission/release.json), [technical archive verification](paper/reuse/release.json), [source checks](paper/reuse/source-replay.json) and [the run record](reuse/RUN_LOG.md).

## Earlier study · Is a Decision in Audio Memory Bound to the Sound It Describes?

[Assignment manuscript](paper/study/study.pdf) · [Poster](paper/study/poster.pdf) · [Source and guide](paper/study/README.md) · [Offline viewer](paper/study/explorer.html) · [Recreate the course ZIP](../README.md#recreate-the-course-zip) · [Release verification](paper/study/release.json) · [Full source verification](paper/study/source-replay.json) · [研究摘要](coupling/README.md) · [口頭報告](paper/study/PRESENTATION.md)

## Training assignment and unedited replies · 13 December 2026

Five training conditions, six paired seeds per condition and two frozen audio backbones give 60 new writers. For the three cross-slot conditions we keep every reader target correct and preserve the counts of ordered question pairs within each option layout. The intervention changes which memory goes to which loss. The primary statistic uses all four answers from two writes on one waveform, before any state edit.

| Sequential FSD50K · 64 groups | Qwen2-Audio | MiDashengLM |
|---|---:|---:|
| Agree, signed score × 100 | +65.5 [61.4, 69.4] | +66.6 [62.5, 70.6] |
| Balanced | 0.0 [−0.4, 0.3] | −0.1 [−0.6, 0.3] |
| Oppose | −59.6 [−63.1, −55.8] | −39.9 [−43.4, −36.3] |
| Balanced minus Matched on new acoustic pairs, pp | +12.1 [10.1, 14.0] | +0.5 [−0.7, 1.6] |
| Balanced minus Matched on original acoustic pairs, pp | −55.8 [−60.1, −51.3] | −59.6 [−63.3, −55.8] |

Intervals resample whole source groups. The planned reversal and ordered contrasts pass in both models. The planned repair criterion fails. A one-question analogue changes sign on 128 unmodified DESED recordings. A separate intervention with archived writers replicates the joint transition on new mixtures. The pooled direction from those earlier checkpoints does not explain the reversal in the new writers.

- [Primary plan](coupling/PROTOCOL.md) · [Evidence and metrics](coupling/DATA.md) · [Comparison sheet](coupling/results.csv) · [Execution and deviations](coupling/RUN_LOG.md) · [Research positioning](coupling/POSITIONING.md)
- Run `bash final_event_k4/paper/study/build.sh cpu` from the repository root for score replay. Use `replay` to include both PDFs. The [reproduction guide](paper/study/REPLAY.md) distinguishes score replay, restoration and single-GPU replication.

## Earlier same-recording intervention · 12 December 2026

[Prior manuscript](paper/binding/binding.pdf) · [LaTeX](paper/binding/binding.tex) · [Earlier replay archive](paper/binding/binding-replay.zip) · [當時研究摘要](answer_binding/README.md)

We test whether a decision written before any reply remains specific to the sound that prompted it. On the same recording we switch the writing question to its opposite-label alternative and transfer a single projection. The reader then answers two separate questions about the other source slot. Only one candidate was mixed in.

The primary outcome requires both replies to start at the original writer label and both to switch to the donor label. All trials count. Relative to an equal-length orthogonal edit, the increase on ESC-50 is 82.0 percentage points for Qwen2-Audio and 80.6 for MiDashengLM. On overlapping UrbanSound8K mixtures the increases are 51.0 and 31.2 points. Supervised classifiers can still distinguish familiar events in the edited memories. The experiments reuse evaluation recordings and leave the meaning of the projection open.

- [Frozen test design](answer_binding/PROTOCOL.md) · [Qwen estimates](answer_binding/qwen/summary.json) · [MiDashengLM estimates](answer_binding/dasheng/summary.json) · [Exploratory margin analysis](answer_binding/MARGINS.md)
- [Earlier cross-recording study](paper/focus/README.md) provides the starting comparison. The donor, targets and endpoint differ from that same-recording experiment.
- [Dialogue and replay routing](evidence_scope/README.md) and the [completed 186-question analysis](evidence_scope/gain_route/README.md) remain separate studies.

### Rebuild the earlier intervention paper

From the repository root on cml30, run the CPU replay with the project environment and TeX Live.

```sh
bash final_event_k4/paper/binding/build.sh replay
```

This regenerates the within-recording results, tables and figures from stored scores, then builds `final_event_k4/paper/binding/binding.pdf`. Use `sources` in place of `replay` to verify the local audio, checkpoints, directions and classifier weights too. The portable archive includes its own README and the earlier studies' numerical summaries.

## Previous experiments and manuscripts

The [earlier CVPR-format manuscript](paper/audio_memory.pdf) covers the initial experiments. All paths and commands below assume the repository root. Writer training uses only 192 ESC mixtures. The same original writer checkpoints are used on sequential ESC mixtures, natural DESED recordings and simultaneous UrbanSound8K mixtures. The audio-only writer uses one latent per recording. Seeds are 17, 23 and 41.

The three-backbone experiment evaluates Qwen2-Audio, Phi-4-multimodal and MiDashengLM on identical test recordings and three writer seeds. MiDashengLM first qualified on the reserved environmental-sound development triples. [Three-model results and replay](third_model/README.md) · [Phi controls](cross_model/README.md) · [Qwen and MiDashengLM readouts](third_model/readout/README.md)

The additional independent Ministral-family checkpoint missed the original development gate. [Voxtral eligibility and provenance](voxtral/README.md)

The same frozen tracker and reader are evaluated on room recordings from STARSS23. The experiment crosses query wording with the presence of dialogue history, replaces one earlier answer, and swaps pairs of recordings with opposite second-event labels. Its supplementary replay looks up the first answer to each topic when the tracker resolves a reference. [Earlier dialogue paper](paper/dialogue_memory.pdf) · [Three-model external results](context_transfer/RESULTS.md) · [Per-topic answer cache](context_transfer/TOPIC_CACHE.md) · [Protocol](context_transfer/protocol.txt) · [Data and reproduction](context_transfer/README.md) · [Same-recording FSD50K comparison](resolved_reader/RESULTS.md)

## Supporting studies and historical results

| Question | Evidence and replay |
| --- | --- |
| Why use event identity? | The 32-group developmental pilot compared the same audio and text-only conditions for identity and order. Qwen's both-correct rates were 60.2% for identity with audio, 0.8% for order with audio and 0% for text alone on either. [Original pilot scores and clustered estimates](task_pilot/analysis.json) |
| Is the question writer's advantage stable? | The matched paired question-only minus audio-only differences were +33.2, +21.7 and +40.4 percentage points across three seeds. [Writer/layout controls](three_seed_results.csv) |
| What actually carries over when the question changes? | Native versus trained readouts separate recoverable evidence from native behavior. Changing one train-estimated original-answer coordinate shifts follow-up decisions toward the donor's old truth across two backbones and three corpora. [Readout comparison](third_model/readout/README.md) · [Controlled donor transplant](decision_axis/README.md) |
| Can removing the old decision recover the second event? | Removing the coordinate weakened old-answer reuse but left follow-up accuracy close to chance. Direct generated yes/no transferred strongly, while unprompted naming had limited sensitivity. [Donor-free removal](axis_neutral/README.md) · [Full-vocabulary formats](answer_format/README.md) |
| What fits in four vectors? | Prospective FSD50K controls isolated differences in native readability of pooled audio, reader length, and preservation of first answers versus acoustic measurements. [Independent pooling study](confirm/README.md) · [Constant repetition controls](read_length/README.md) · [Fixed-byte records and standalone reader](split_store/README.md) |
| What survives a change of corpus and phrasing? | MiDashengLM maintained both first and later positive paraphrases on DESED. Qwen's text-only classifier and acoustic reader both limited transfer. [Format gates, text confusion and external test](external_route/README.md) |
| How competitive is the feature archive? | Conventional Opus plus re-encoding provided a strong accuracy baseline within the same byte ceiling; first-read latency and resident-feature reuse were measured separately. [Byte-matched waveform and timing controls](wave_cache/README.md) · [Native time resolution at fixed storage](native_rate/README.md) |

The research contribution concerns the causal use of a previous binary decision in a reusable audio memory and the separate tests of first-answer and acoustic storage. Relevant work has studied query-agnostic audiovisual memory selection, answer preservation after audio compression and history interference in speech QA. These studies use different memory objects, models or evaluation goals. The record supports no general best-compression or universal-erasure claim. [Transfer Once, Ask Locally](https://arxiv.org/abs/2611.23085) · [Task-Aware Answer Preservation](https://arxiv.org/abs/2605.06631) · [The Right Source Is Not Enough](https://arxiv.org/abs/2611.05124)

With restored project waveforms and pinned FSD source metadata in the study environment, run `final_event_k4/wave_cache/prepare_codec.py` with the project Python to rebuild any missing conventional streams. Run `python final_event_k4/reproduce.py --research` for the CPU source, prediction and archive audits and grouped outcome summaries. Each GPU experiment has its own sequential single-device launcher. Workstation jobs may share a GPU with other users. The Opus confirmation queue keeps one project GPU stage active and selects a compatible card with enough free memory. Other runs using the repair launcher can set EVENT_SHARED_MIN_FREE_MIB to the required free memory in MiB. The three writer seeds share underlying audio; reported intervals resample the source groups, not seed-by-question rows.

The [prospective 24 KiB comparison](opus_confirm/RESULTS.md) reports original-question and follow-up accuracy, archived bytes, and the time to read both questions with feature caching on three checkpoints and 192 new recordings.

The [direct-answer and seven-turn comparison](opus_dialog/RESULTS.md) reuses those recordings to compare two equal-size headers on the same Opus streams. It tests paraphrases, negation, references to an earlier question and an additional event, and includes the cost of writing the archive.

The [independent recording and routing replication](route_replication/RESULTS.md) compares direct answers with answer coordinates on new uploaders. A text-only guard checks explicit negation and agreement between answer layouts before allowing a prior answer to be reused. It is evaluated on the original script and four new question forms.

The [prospective polarity test](polarity_transfer/RESULTS.md) freezes the wording rule and applies it to unseen DESED videos. It covers every independent non-speech event on each record, reports class-balanced recognition, and tests negation outside the main proposition.

The [adaptive reader experiment](adaptive_route/RESULTS.md) fits a CPU routing policy to previous recordings, freezes it, and tests new recordings and wording on three backbones. It measures individual reads and eight-question sessions against the polarity rule and always re-listening.

The [frozen routing dialogue test](natural_dialog/RESULTS.md) compares four live readers on independently worded, answer-contingent conversations. Sign-preserving interventions test whether coordinate magnitude adds predictive value on identical dialogue histories.

The [three-event dialogue comparison](three_event/RESULTS.md) freezes the resolver and compares a cached native Yes/No, the projected coordinate, its sign alone, a waveform-derived Yes/No, and acoustic replay on 160 new FSD50K recordings. It reports accuracy, audio calls, measured write and read costs, and performance by referent.

## Reproduce the initial studies on CPU

The three-writer comparison is in [three_seed_results.csv](three_seed_results.csv). The [transfer results](query_transfer/summary.csv) include paraphrases, matched, independent and copied answers. [Single-recording results](query_transfer/single_clip/summary.json) and the [urban replication](query_transfer/urban/summary.json) contain per-seed and class-specific scores, source-group intervals and paired contrasts. For the new single-recording and urban summaries, each three-number estimate lists the mean, lower and upper 95% bounds. [Urban rank diagnostics](query_transfer/urban/rank_audit.json) and the [present/absent control](query_transfer/polarity/summary.json) are secondary analyses. The protocol files record the stage at which each analysis was added.

For analysis from the included raw predictions and writer checkpoints, use Python 3.10, NumPy 2.2.6 and pandas 2.2.3. A CPU run does not load the audio backbone. Build the PDF from the summaries with TeX Live, BibTeX and the included CVPR style.

    python final_event_k4/reproduce.py
    python final_event_k4/paper/build_paper.py

The frozen acoustic backbone and original sound recordings have their own distribution terms. The study includes lightweight writer weights and class-specific readout weights. Inspect the [waveform checksums](waveform_sha256.json), [ESC parent manifests](groups.json), [DESED provenance](query_transfer/provenance.json), and [urban source records](query_transfer/urban/sources.json). The 320 ESC, 128 DESED, 320 first-stage urban and 112 independent urban confirmation waveforms can be reconstructed from pinned public sources. Run from the repository root with the full study dependencies. An existing directory of original data can be passed separately for each domain with the option shown below.

    python final_event_k4/restore_audio.py all
    python final_event_k4/restore_audio.py esc --local-sources /path/to/ESC-50/audio
    python final_event_k4/query_transfer/verify.py

The SHA-256 comparison is applied to each rendered WAV. Urban covers four source quartets from each of the ten official folds and excludes every source ID in the included exclusion inventory. The frozen setup uses ESC-50 revision 33c8ce9, UrbanSound8K metadata at danavery/urbansound8K revision 8aa9177, audio at MahiA/UrbanSound8K revision 1b81157, and DESED's DynamicSuperb snapshot c72b4ec. The urban manifests support replaying the exact source allocation from the included metadata and exclusion IDs with query_transfer/urban/prepare_urban.py. The two gain levels share sources. This is a constructed event-presence evaluation.

## Replay the initial model experiments on a workstation

Use a local workspace with the model, temporary files and caches on its data volume. On the study workstation use /tmp2 or /tmp3. The launchers verify that the selected GPU is idle and the current user has no GPU process, expose one card, pin to four CPU cores and cap numerical-library threads. Run all GPU jobs sequentially. Training used an RTX 6000 Ada. Confirm physical GPU availability for each invocation. The launchers expect a repository-local .venv.

Install the CUDA 12.1 wheel of PyTorch 2.5.1, then [the pinned dependencies](requirements-study.txt). Run setup_model.py once with network access to fetch the pinned model revision to the workspace. Launchers run offline.

    export TMPDIR="$PWD/final_event_k4/tmp"
    export HF_HOME="$PWD/final_event_k4/cache/hf"
    export XDG_CACHE_HOME="$PWD/final_event_k4/cache"
    export PIP_CACHE_DIR="$PWD/final_event_k4/cache/pip"
    mkdir -p "$TMPDIR" "$HF_HOME"
    python3 -m venv .venv
    .venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    .venv/bin/pip install -r final_event_k4/requirements-study.txt
    .venv/bin/python final_event_k4/setup_model.py
    .venv/bin/python final_event_k4/restore_audio.py all

For a minimal end-to-end GPU check on an archived checkpoint, run the smoke entry on a free GPU after restoring audio. It checks one published waveform, eight native choices and the single-recording score.

    EVENT_WRITER_SEED=17 bash final_event_k4/query_transfer/launch.sh 5 smoke

For each seed, run the following stages on a free physical GPU. Replace 5 with its actual index. The original and follow-up stages recognize matching saved checkpoints and regenerate scores. Query extraction and training are deterministic in design, while GPU/library numerics can vary across devices. Compare resulting metrics and checkpoint metadata.

    export EVENT_WRITER_SEED=17
    bash final_event_k4/launch.sh 5
    bash final_event_k4/query_transfer/launch.sh 5 experiment
    bash final_event_k4/query_transfer/launch.sh 5 readout
    bash final_event_k4/query_transfer/launch.sh 5 single_extract

Repeat for 23 and 41. Fit the single-recording decoders from all three sets of training states. Then set EVENT_WRITER_SEED for each of 17, 23 and 41 in turn and run the urban and polarity stages. Each command waits for the previous GPU process to finish.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python final_event_k4/query_transfer/single_clip/decoder.py
    bash final_event_k4/query_transfer/launch.sh 5 urban_score
    bash final_event_k4/query_transfer/launch.sh 5 polarity_score
    bash final_event_k4/query_transfer/launch.sh 5 replication_score

For retraining from initialization, create a separate directory with the frozen inputs and training code. Set up its environment, restore audio, and run the same GPU commands there. The new directory starts without writer weights, decoder weights, feature caches or test predictions.

    python final_event_k4/fresh_workspace.py /absolute/new/research-workspace

A single held-out memory can be scored independently. Supply an array of shape (4, 4096) from the question writer of the indicated seed and an exact supported target question.

    python final_event_k4/query_transfer/single_clip/predict.py final_event_k4/query_transfer/single_clip/17/decoder.npz one_memory.npy 'Can you hear a dog barking?'

## Read the same saved memory twice

The route uses the original frozen reader for the writer event and a calibrated linear readout for another supported event. A saved memory contains four float32 vectors, its writer question, seed and checkpoint hash. The supported new questions are stored in the decoder bank's labels array. The first command below writes a memory for a real archived mixture. The second answers two questions from that file, sharing the latent. For entirely new supported questions the ask entry can also run directly on CPU.

    EVENT_WRITER_SEED=17 bash final_event_k4/query_transfer/launch.sh 5 route_memory write final_event_k4/query_transfer/urban/clips/g00-02-0dB.wav 'Can you hear an air conditioner?' final_event_k4/tmp/example.npz
    bash final_event_k4/query_transfer/launch.sh 5 route_memory ask final_event_k4/tmp/example.npz 'Can you hear an air conditioner?' 'Can you hear an engine running?'

The [routing results](query_transfer/routing/summary.json) give the literal same-memory test under the fixed_memory key. The second aggregation holds the reader target fixed to compare pooled acoustic features on the same vocabulary. The two estimands differ when only one of the source quartet's events has a trained decoder.

The [independent replication](query_transfer/replication/summary.json) evaluates the two branches against both always-native and pooled-ridge on 28 additional quartets. Both queried events are in the trained vocabulary. Its [protocol](query_transfer/replication/protocol.txt) and [hash inventory](query_transfer/replication/inputs.json) bind the sources and the frozen readers.

The [side-specific repair experiment](repair/RESULTS.md) compares the two adaptation sites and reports prospective verification on disjoint natural recordings.

The [prospective multi-topic resolver study](topic_tracker/RESULTS.md) compares the original resolver, a frozen incremental topic tracker, and acoustic replay across Qwen2-Audio, MiDashengLM and Voxtral. It includes 136 new recordings and independently model-authored three- and four-topic conversations. [Per-topic accuracy and read cost](topic_tracker/by_topic.csv) · [Script-level antecedents](topic_tracker/script_referents.csv) · [Paired contrasts](topic_tracker/contrasts.csv)

The [paired acoustic prompt experiment](resolved_reader/RESULTS.md) sends the frozen tracker’s question to the acoustic reader on the same replay decisions. It records per-turn costs for both wordings at all three seeds, plus a fixed-history comparison for the second topic. [Results by topic](resolved_reader/by_scope.csv) · [Second topic by seed](resolved_reader/B_by_seed.csv)

## Source projects

ESC-50 comes from [Piczak's repository](https://github.com/karolpiczak/ESC-50), UrbanSound8K from [the UrbanSound project](https://urbansounddataset.weebly.com/urbansound8k.html), and the domestic evaluation from [DCASE 2019 Task 4](https://dcase.community/challenge2019/task-sound-event-detection-in-domestic-environments). The model is [Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct/tree/0a095220c30b7b31434169c3086508ef3ea5bf0a). The report uses the [CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/tree/12909ae437f6dbc7435069cfdb4ca44c18e6a02f).
