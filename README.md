# When to Bind a Question to Audio Memory

**Multimodal AI Final Project · 20 December 2026**

[Paper · 8 pages plus references and appendix](final_event_k4/paper/four/report.pdf) · [A0 poster](final_event_k4/paper/four/poster.pdf) · [Three-minute guide](final_event_k4/paper/four/speaker.html) · [Interactive examples](final_event_k4/paper/four/four.html) · [中文摘要與展示](final_event_k4/paper/four/README.md) · [Code and evidence](final_event_k4/four_query/README.md)

**Can a first question cost us a later answer even when two different first questions elicit the same reply?** We study a recording that must be stored for later questions. The reader receives four acoustic vectors and the current prompt in one call. Every pair requires two correct decisions with the same option order. No earlier answer enters the prompt.

- **Training can reverse the direction of errors.** Across 60 fitted writers we change which memory each supervised question reads. The label for that question stays correct. Later answers can follow or invert the first question's truth. Even under inversion, Qwen2-Audio and MiDashengLM agree with their [own first predictions](final_event_k4/four_query/prediction_check.json) 90.54% and 80.55% of the time.
- **Three summary scores miss part of the loss.** We give [sharp bounds and a constructive proof](final_event_k4/four_query/review_region.py) for what can be learned from original accuracy, follow-up accuracy and a signed direction score. These three alone never establish a positive gain on pairs with invariant earlier responses. Individual answers let us measure that gain.
- **The choice of reference matters.** A writer that sees no question can rescue follow-ups. Matching training exposure strengthens the original-question baseline enough to change the retention conclusion for Qwen.

### Testing the cue on 40 new source quartets

The [plan](final_event_k4/four_query/review_protocol.md) follows an exploratory analysis on 80 earlier quartets. We [froze the writers, data and code](https://github.com/JianBin0218/mai-final/commit/7ec96803d34c5c84bab7129b572cf068a1128df5) before [scoring the 40](https://github.com/JianBin0218/mai-final/commit/a3fc44afc9cae874e5fc4209dcc4ebb52abd2828). Change one sound and ask one question across two recordings. Keep the sound pair, Cued selector weights and read prompt fixed. Compare writing with the current question against two earlier cues whose correct answers are opposite.

| Net gain from changing the writing question (pp) | Qwen2-Audio | MiDashengLM |
|---|---:|---:|
| All trials | +34.93 [29.70, 40.14] | +3.74 [0.52, 6.80] |
| Contribution outside complete following and inversion patterns | +28.88 [23.55, 34.21] | +3.23 [0.20, 6.07] |
| Of which, the two earlier cues give identical replies on each file | +20.89 [16.28, 25.70] | −0.13 [−2.60, 2.16] |

All contributions count wins minus losses over **all trials**. The last row is a subset of the second. Both readers meet the first two criteria with pointwise 95% intervals resampling quartets, then quartets and six fits together (shown). The stronger third result holds only on Qwen. The MiDashengLM second-row lower limit falls to −0.23 when omitting the development fit. See [all estimates, the oracle over earlier responses and sensitivity checks](final_event_k4/four_query/review_study.md).

### Matching training exposure

Matched+ writes through a language model given a question. Fixed pools audio before any question arrives. Matched+, Cued and Fixed use the same [1,344 training mixtures, 10,752 question exposures and 448 updates](final_event_k4/four_query/evidence/review/budget.json). Computation, optimizer and parameter count differ. Each file holds four BF16 vectors, 32 KiB for Qwen2-Audio or 28 KiB for MiDashengLM.

| New 40 · paired accuracy | Matched+ original | Matched+ follow-up | Fixed, either | Fixed − original (pp) | Fixed − follow-up (pp) |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | 69.38% | 6.12% | **67.16%** | −2.21 [−6.95, 2.19] | +61.04 [54.57, 67.37] |
| MiDashengLM | 63.57% | 6.21% | **68.72%** | +5.16 [0.03, 10.68] | +62.51 [56.68, 68.39] |

We require the lower limit on original accuracy change to reach −5 pp, a clear follow-up gain and single accuracy above 50%. Fixed passes against the original 192-mixture writer and against Cued. **Qwen misses retention against Matched+.** Giving each writer its own best of eight development settings or resampling the two families' fits independently leaves these decisions unchanged.

### Earlier tests on separate recordings

The [familiar-name test](final_event_k4/four_query/PLAN.md) and [withheld-name test](final_event_k4/four_query/TRANSFER.md) each use 80 different quartets and the **192-mixture** Matched reference. They supported the original retention claim. With 31 names absent from writer fitting, pooling full encoder features in Wide raises Qwen paired accuracy from 33.92% to 40.48%. Restoring only the pooled features gives 40.42%. Restoring only the attention scores gives 33.83%. The [archived comparisons](final_event_k4/four_query/transfer.json) track gains and lost answers separately. All names occurred in earlier evaluations. Pretraining exposure is unknown.

### What survives retraining on natural recordings?

On Clotho-AQA we require two correct answers on **one recording**, one yes and one no. We used 80 files for development and [locked the test](https://github.com/JianBin0218/mai-final/commit/e9baab822faeae7668c9ab47de37112585ceb367) before scoring 400 human questions on 100 other files. A fourth set of 472 recordings supplies training examples. These are internal splits of public training and validation data.

The [original study](final_event_k4/four_query/natural_study.md) found that learning from the full reader's scores alone passed only on MiDashengLM. The secondary Lab control uses 1,888 human answers. Both readers passed all five tests with six fits paired by seed. Qwen's retention depended on that choice. Only 296 of the 720 ways to pair the same fits reach the −5 pp lower limit using the full empirical bootstrap distribution.

We [locked ten new fits per side](https://github.com/JianBin0218/mai-final/commit/affb6f40499edde427fe70bdcf9611fd829b0ce5) before reading the same 100 recordings again. The intervals below resample 50 intact exchanges together across methods and training runs independently across families. Lab shares its index with its Wide parent. The Matched reference here uses the original 192 training mixtures.

| Ten new fits | Lab | Matched original | Lab minus original (pp) | Lab minus follow-up (pp) | Lab minus Wide (pp) |
|---|---:|---:|---:|---:|---:|
| Qwen2-Audio | 60.14% | 59.55% | +0.59 [−13.84, 10.69] | +46.10 [32.11, 55.91] | +4.93 [1.14, 9.00] |
| MiDashengLM | 75.11% | 49.95% | +25.16 [17.08, 33.36] | +49.89 [42.73, 56.51] | +2.03 [−1.98, 6.31] |

**Only MiDashengLM passes all five tests in the replication.** Its supervised writer trails raw audio by 5.89 pp. One Qwen fit, seed 2015, reached 48.64% on the second training epoch and 3.625% on paired questions after adaptation. We kept it. On a separate stress test with 20 previously unused, unbalanced files, Qwen misses retention and MiDashengLM has no clear advantage over text. See the [complete follow-up](final_event_k4/four_query/review_study.md) and the [locked stability plan](final_event_k4/four_query/stability.md).

**A separate Qwen result on training stability.** We [specified 30 further fits per family](https://github.com/JianBin0218/mai-final/commit/660e748127f4a8f10f7265c616d6648e68c81784) after seeing the ten, then [locked the weights and flags](https://github.com/JianBin0218/mai-final/commit/ac3cacd5439f098f654f17aa371cdf2137de24c8) before scoring. One Fixed run again failed to exceed chance during the second epoch. Its Lab descendant reached 4.75% paired accuracy. With every run retained, Lab reached 64.53% on the same 100 files and 42.97% on the other 20. Qwen passed all five criteria on both samples in this check. Lab minus Matched on original pairs was +4.01 [−3.05, +10.65] and +6.94 [−1.39, +16.53] pp, respectively. A single training retry on a flag would add an estimated +2.06 [0.00, +6.03] pp on the 100 files. Its benefit remains uncertain. See [all fit outcomes](final_event_k4/four_query/stability_results.md).

These fits use no new recordings. The estimates use the 192-mixture reference and leave the earlier two-reader decision unchanged. A [separate hardware check](final_event_k4/four_query/evidence/review/retrieval.json) replays all 112,000 A/B reads from the ten-fit comparison on the same 100 files. Changing retrieval hardware shifted some replies without changing a threshold decision.

### Reproduce the release

Download the two PDFs and two HTML files together and open `speaker.html`. For a clean checkout, the following CPU command rebuilds both ZIPs from the tracked files using the Python standard library. The [verification receipt](final_event_k4/paper/four/release.json) records the hashes. The archives contain no audio. See [replay instructions](final_event_k4/paper/four/README.md) to recompute the scores and build the documents.

```sh
taskset -c 0-3 python3 -B final_event_k4/paper/four/bundle.py
```

## Previous course release · storage budget

**Multimodal AI Final Project · 15 December 2026**

[Course paper · 17 pages](final_event_k4/paper/submission/report.pdf) · [Code and packaging](final_event_k4/paper/submission/README.md) · [Technical report · 56 pages](final_event_k4/paper/reuse/reuse.pdf) · [A0 poster](final_event_k4/paper/reuse/poster.pdf) · [Offline experiments](final_event_k4/paper/reuse/explorer.html) · [中文摘要](final_event_k4/reuse/README.md) · [中文口試稿](final_event_k4/paper/reuse/PRESENTATION.md) · [Handoff](SESSION_HANDOFF_2026-12-12.md)

A writer trained to remember one answer may repeat it when asked about a different sound. We trace this behavior to the assignment of questions to memories during training. Our solution stores compressed acoustic features once, before receiving any question. For each request, a reader can use the recovered features directly or apply the original writer with the current question.

We test a pair of recordings that differ by one sound. The reader must answer the same question correctly on both, with separate calls. On 80 new source groups using familiar event names, the first code fits into the same bytes as four BF16 vectors per file.

| Model | Bytes per file | Both answers correct after changing question | Original pair change (pp) |
|---|---:|---:|---:|
| Qwen2-Audio | 32 KiB | 6.78% → 65.74% | +0.59 [−1.35, 2.51] |
| MiDashengLM | 28 KiB | 5.40% → 69.69% | +7.46 [5.26, 9.62] |

The same-file control isolates the question the writer receives. Holding the bytes, writer, number of calls and read lengths fixed, changing from the initial to the current question gains **58.97 and 57.05 percentage points**. This differs from the comparison to stored vectors above, where MiDashengLM uses a direct read.

The first code loses 11.15 points on Qwen's original questions with names withheld from writer training. A second code uses directions fitted to each recording. Both models meet the original five-point retention margin and improve transfer on two further samples of 128 and 64 source groups. A literal half-file also passes there. Retaining the entire file and fetching the second half only on demand saves about 40% per independent request, or 21–27% across four binary requests with byte caching. The reader still processes 256 or 51 acoustic positions on these mixtures. The main storage result does not establish success under a four-position inference limit.

On a separate set of 80 recordings and 320 human yes/no questions, the two-question success rates rise from 15.0% to 65.3% and 22.9% to 83.1%. The combined task and efficiency test fails because Qwen saves only 28.85% of bytes on average, short of the 30% lower-bound requirement. See the [complete decision](final_event_k4/reuse/field_decision.json).

For [328 short-answer prompts](final_event_k4/paper/reuse/explorer.html#tab=words&m=qwen&lang=en) on 164 recordings, the same storage rule supports generating words and numbers. Matching at least one of three references improves from 10.00% to 37.80% on Qwen and from 24.03% to 48.17% on MiDashengLM. Both [pass](final_event_k4/reuse/reply_decision.json) the five-point retention test against full audio. Neither has a clear accuracy advantage over equal-sized Opus. If only one reference is accepted per question, [tie resolution](final_event_k4/paper/reuse/explorer.html#tab=words&m=dasheng&item=28&ties=low&lang=en) can change the MiDashengLM retention decision. The first 80 recordings also support [two binary answers and a generated response from the same file](final_event_k4/paper/reuse/explorer.html#tab=suffix&m=qwen&pool=2&word=1&lang=en).

### Course paper and code

The [course paper](final_event_k4/paper/submission/report.pdf) is self-contained. It has eight pages of main text, two pages of references and seven pages of selected appendices. [Build instructions and the page guide](final_event_k4/paper/submission/README.md) cover the release and its checks.

From the repository root, the following command reconstructs the course ZIP using the tracked PDF, code and data. On GitHub checkouts it uses `restore_scores.py` to verify and expand the four per-model score archives. Two scores used directly by the paper build are already available. The [release receipt](final_event_k4/paper/submission/release.json) pins the archive hash. Open the top-level `report.pdf` in the extracted package.

```sh
taskset -c 0-3 python3 -B final_event_k4/paper/submission/bundle.py
```

### Explore and reproduce the technical study

Start with the [bilingual poster companion](final_event_k4/paper/reuse/tour/start.html) in a browser. Ask about laughter, then change just the first question to a train. Both recordings and all four readers use the same sound substitutions. The [compact offline package](final_event_k4/paper/reuse/tour/README.md) contains the earlier article and technical report, the poster and the evidence browser. Use the separate course paper above for the final manuscript. A [standalone Python check](final_event_k4/paper/reuse/tour/EXACT.md) sums the complete empirical bootstrap distribution from the saved answers. All three primary criteria pass in both models, even when resampling the six fits together with the source groups.

- Try the [same-recording comparison](final_event_k4/paper/reuse/explorer.html#tab=read&m=qwen&g=1&four=1&lang=en), the [four-question cache](final_event_k4/paper/reuse/explorer.html#tab=suffix&m=qwen&pool=0&case=3221&order=1&lang=en) or the [human prompts](final_event_k4/paper/reuse/explorer.html#tab=suffix&m=dasheng&pool=2&lang=en). Open the HTML locally for interaction. Playback requires optional audio.
- [Technical report sources](final_event_k4/paper/reuse/README.md) · [Provenance and replay](final_event_k4/paper/reuse/REPLAY.md) · [Estimates](final_event_k4/reuse/estimates.csv) · [Data dictionary](final_event_k4/reuse/DATA.md) · [Command line interface](final_event_k4/reuse/INTERFACE.md)
- The [independent checker](final_event_k4/reuse/one_bit.py) asks whether a pooled score from the earlier writers suffices to verify twelve decisions on the controlled samples. This retrospective implication needs a trusted score for those same trials.

Run these commands from the repository root on Linux with Python 3.10. The CPU replay requires NumPy 2.2.6 and cores 0–3. Rebuilding the PDFs also requires the [document dependencies](final_event_k4/paper/reuse/REPLAY.md).

```sh
if [ -f restore_scores.py ]; then taskset -c 0-3 python3 -B restore_scores.py; fi
s=final_event_k4/paper/reuse
taskset -c 0-3 python3 "$s/restore_archive.py"
bash "$s/build.sh" cpu
```

The command with `restore_archive.py` reconstructs the underlying `audio-memory-reuse.zip` from the original checkout and verifies its [release hash](final_event_k4/paper/reuse/release.json). To rebuild both documents as well, use `bash "$s/build.sh" replay`. The [separate source replay](final_event_k4/paper/reuse/source-replay.json) rechecks the recordings and cached representations locally. Both replays generated the same archive. To make the 2.34 MB tour with a standard Python installation, run `taskset -c 0-3 python3 "$s/tour/build.py"` and extract `final_event_k4/paper/reuse/tour/audio-memory-tour.zip` to a new folder. Open `START.html` there. The combined release includes the earlier assignment study below.

## Earlier study · Is a Decision in Audio Memory Bound to the Sound It Describes?

**2026 Multimodal AI Final Project · 13 December 2026**

[Paper and appendix](final_event_k4/paper/study/study.pdf) · [A0 poster](final_event_k4/paper/study/poster.pdf) · [Interactive responses](final_event_k4/paper/study/explorer.html) · [CPU replay and code](final_event_k4/paper/study/REPLAY.md) · [中文研究摘要](final_event_k4/coupling/README.md) · [交接](SESSION_HANDOFF_2026-12-12.md)

Can a four-vector memory written for one sound support a question about another? On the same recording, two replies can change together while accuracy stays at 50%. We show that training can reverse which way they move. Every reader question retains its correct label. No earlier reply enters the memory.

In the primary test, we use 256 new FSD50K sources in 64 disjoint groups. Changing the training assignment from Agree to Oppose takes the signed dependence score from +65.5 to −59.6 for Qwen2-Audio and from +66.6 to −39.9 for MiDashengLM. Both changes persist when training seeds and source groups are resampled together. Balancing the assignments largely removes the dependence but costs over 55 percentage points on paired recognition of the original target.

- [Paper sources and guide](final_event_k4/paper/study/README.md) · [中文講稿與答辯](final_event_k4/paper/study/PRESENTATION.md) · [Study design](final_event_k4/coupling/PROTOCOL.md) · [Estimates and intervals](final_event_k4/coupling/results.csv)
- [Reproduction instructions](final_event_k4/paper/study/REPLAY.md) cover both CPU replay and optional model replication. To recompute the results and rebuild both PDFs, run `bash final_event_k4/paper/study/build.sh replay` from the checkout root.
- [Study history](final_event_k4/README.md) includes the earlier [same-recording intervention](final_event_k4/paper/binding/binding.pdf) and [186-question study](final_event_k4/evidence_scope/gain_route/README.md). The sections below describe earlier code and data. Use the [combined guide](final_event_k4/paper/reuse/REPLAY.md) for the current work.

## Recreate the course ZIP

This command restores the earlier assignment study. For the current paper use the [course package](#course-paper-and-code) above.

The checkout includes all inputs for the 624-file archive. From a clean checkout on Linux, run this command before rebuilding the PDFs. It uses the Python 3.10 standard library and verifies the ZIP against the [release SHA-256](final_event_k4/paper/study/release.json).

```sh
python3 final_event_k4/paper/study/restore_archive.py
```

The command writes `final_event_k4/paper/study/audio-memory-study.zip` (86.6 MiB). You can also [replay the results](final_event_k4/paper/study/REPLAY.md) directly in the checkout.

## Earlier work on audio latents

[早期研究計畫與紀錄](PROJECT_HANDOFF.md) · [早期 A／B／C 總覽](https://mai-audio-research-overview.fastskunk.chatgpt.site) · [總覽頁原始檔](docs/index.html)

**When Qwen2-Audio-7B-Instruct can still access the original audio, do the latents it produces affect its answers?** In the primary B4 comparison, we keep the trained model, audio, question, and choices fixed and intervene on the latents. We measure changes in predictions and scores, then use paired recordings to test whether changes follow the substituted audio evidence.

The hard bottleneck routes audio evidence through K vectors. The external compressor (A) provides a capacity baseline. Readout and adapter experiments (C) help diagnose which evidence can be recovered. B4 tests reliance on the model's own latents, with multi-step reasoning as a follow-up question. See [主實驗與對照](PROJECT_HANDOFF.md#主實驗與對照) and [當時的規劃](PROJECT_HANDOFF.md#下一步). The sections below document the implementation and previous experiments.

[第三位組員的研究交接：C 線，讓回答端讀取壓縮證據](PROJECT_HANDOFF.md#c-線讓回答端讀取壓縮證據)

The shared server is cml30 (`/tmp2/b12902071/m_final`), but every script runs on any machine with one 24 GB GPU. The Git checkout contains code and small result files. The `.venv`, model, audio and checkpoints stay on the machine that runs them.

## Set up a new machine

Run every command from the checkout root; result files store data paths relative to it.

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt
.venv/bin/python download_model.py        # ~16 GB into model/, pinned revision
.venv/bin/python prepare_clotho.py        # Clotho-AQA audio and question manifest
.venv/bin/python prepare.py               # ESC-50 / CompA-Order pilot pairs
```

Several checkouts or worktrees on one machine can share a single model copy: set `MAI_MODEL_DIR=/path/to/model`. To share audio, symlink `data` to one prepared copy, because manifests record paths as `data/...`. Write checkpoints under `runs/`, which Git ignores; copy only `train.json`/`pool.json` into `phase2/<name>/`.

`track_comparison.py` defaults to the cml30 layout. Use `--host local` to run in this checkout, or `--host <ssh-alias> --project-dir <path>` for another server; `MAI_HOST`, `MAI_PROJECT_DIR` and `MAI_PYTHON` set the same defaults from the environment.

## Reproduce on the prepared server

Choose one available GPU after checking `nvidia-smi` and the lab limits. Substitute its index for N. Use a persistent SSH terminal and run the commands inside tmux.

```bash
cd /tmp2/b12902071/m_final   # or your own checkout
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python prepare.py
RESULT_DIR=results_repeat .venv/bin/python baseline.py
.venv/bin/python prepare.py --all-order
PAIR_FILE=data/all_order.json RESULT_DIR=results_order_repeat .venv/bin/python baseline.py
```

The model directory holds Qwen/Qwen2-Audio-7B-Instruct revision 0a095220c30b7b31434169c3086508ef3ea5bf0a. The dataset sources and revisions are in prepare.py. The ESC-50 pilot draws one fold-5 clip per category and pairs different categories. The CompA-Order pilot samples original/reverse pairs from the gijs mirror. The expanded evaluation uses all matching pairs in that mirror. The two order evaluations overlap.

The two clips in each pair share the exact prompt and options. The score is the difference between the logits for B and A at the first output token. No generation or training is required. Swapping the two recordings permutes the two measured predictions exactly, so the script reuses those predictions. Swapped accuracy is scored against the original labels. Text-only accuracy is 50% by construction. The pair-level score counts pairs with both recordings identified correctly.

## Phase 2 bottleneck smoke test

On cml30, use the same project directory, environment and single-GPU selection as above. Training and evaluation are separate entry points. Use a fresh output directory when rerunning training.

```bash
.venv/bin/python bottleneck.py train --k 16 --seed 17 --steps 16 --out smoke16_repeat
.venv/bin/python bottleneck.py eval --k 16 --seed 17 --out smoke16_repeat
```

This is a parallel resampler over projected audio features, with a frozen Qwen decoder. The decoder rebuilds its text embeddings and receives only the slots at the audio placeholder, with no first-stage cache. Four fixed binary tasks use eight training recordings from fold 1 and eight held-out recordings from fold 5. Per-example predictions, losses and memory measurements are in the JSON files. Keep the checkpoint on the server. This smoke test uses audio-only compression and measures engineering feasibility.

## Matched Clotho-AQA pilot

Prepare the audio archive and the question manifest on cml30 from the project directory:

```bash
.venv/bin/python prepare_clotho.py
```

The script verifies the published archive and annotation checksums, uses the official training and validation splits, and chooses one unanimously positive and one unanimously negative question per recording. It selects 48 training and 32 validation recordings with seed 17. The test split is unused.

From the local checkout, with the code synced to cml30, choose a free GPU with enough memory and run both arms sequentially. Replace N with its physical index, and use a new tag for each repetition. By default the runner stores per-step metrics in the remote log. Add --wandb for direct server-side tracking. The runner passes the local .env key over SSH standard input for the life of the remote process. Audio and checkpoints remain on cml30. Keep the local runner connected throughout the pilot.

```powershell
python -u track_comparison.py --gpu N --tag clotho-k16-repeat --steps 192
python compare_pilot.py clotho-k16-repeat
```

On a machine that already has the model and data, run both arms in place instead, optionally from a shared parent checkpoint:

```bash
.venv/bin/python -u track_comparison.py --host local --gpu N --tag mywarm-k16-s17 --out-root runs --init-from runs/my-parent/compressor.pt
.venv/bin/python compare_pilot.py mywarm-k16-s17
```

To evaluate a saved conditioned checkpoint directly on cml30, select the GPU as above and run:

```bash
.venv/bin/python bottleneck.py eval --clotho --conditioned --out clotho-k16-repeat-question
```

Both arms decode the same question and A/B options. Only the conditioned compressor sees the question stem. Wrong-question evaluation uses the other stem for the same recording and keeps the original decoder input. Confidence intervals in compare_pilot.py resample whole recordings.


## 共用起點續訓（A、B 組）

在 cml30 專題目錄、選定一張 GPU 後執行。A、B 使用同一份 Clotho manifest、父 checkpoint、seed 17、K=16、192 次更新與學習率 0.001。兩組都重建 AdamW。題幹投影在兩組起始時均歸零；每次續訓前逐一對比 64 個驗證問題的 A/B logits，另在一個訓練樣本上檢查題幹投影梯度。此檢查不更新模型。

```bash
# A：已執行。重跑請換新的 --out。
.venv/bin/python bottleneck.py train --clotho --steps 192 --seed 17 --k 16 --init-from clotho-k16-s17-audio/compressor.pt --out warm-k16-s17-audio
# B：從相同的原始父 checkpoint 起跑。
.venv/bin/python bottleneck.py train --clotho --steps 192 --seed 17 --k 16 --init-from clotho-k16-s17-audio/compressor.pt --out warm-k16-s17-question --conditioned
```

使用 GitHub checkout 的 bottleneck.py；本輪 cml30 共享根目錄上的該版本另存為 bottleneck_a.py，讓其他使用者可繼續使用舊入口。兩組 train.json 內的 warm_start.sha256 應相同。將兩份結果各放入本機 phase2/ 下同名資料夾後，執行 python compare_pilot.py warm-k16-s17。

## A 組容量與固定平均池化對照

沿用 Clotho 小型驗證集。兩個學習式容量版本皆從頭訓練 192 步；這裡的 K=16 比較對象為 clotho-k16-s17-audio，而非額外續訓 192 步的 warm 版本。固定池化沿時間將 projected audio features 做 adaptive average pooling，再交給同一個凍結解碼器，沒有訓練參數。以下在 cml30 專案環境、選好單卡後執行。重跑時換新的輸出路徑。

```bash
.venv/bin/python bottleneck.py train --clotho --k 4 --seed 17 --steps 192 --out capacity-k4-s17-audio
.venv/bin/python bottleneck.py pool --clotho --pool-ks 4 16 --out capacity-fixed
```

在本機 repo 執行 `python compare_capacity.py` 可從已保存的逐題預測重建準確率、同錄音兩題皆對數、問題層級的勝負數，以及以錄音為單位的配對 bootstrap 區間。

### A 線：用多個訓練 seed 重測容量

在準備好的 cml30 專案目錄、選好一張 GPU 後執行 `bash run_capacity_seeds.sh 23 41`。每個 seed 依序跑 K=4 和 16，每次從頭更新 192 步。腳本沿用同一份資料 manifest，已完成且有結果與權重的設定會跳過。每次只啟動一個程序。若在分開的工作目錄使用共用資料，先確認模型、資料和環境路徑正確。

把各 run 的 train.json 放入 phase2/ 下同名資料夾後，本機執行 `python analyze_capacity_types.py`。如只分析特定 seed，可用 `--seeds 17`。程式以錄音、題幹及正解核對資料，輸出逐 seed 成績、yes/no 表現、依題型的淨增答對數及每個 seed 都翻轉的題目。

題型檔 phase2/capacity_question_types.csv 依題目文字預先固定，採單一主要標籤。time_pattern 涵蓋時序、規律與持續性；acoustic_property 涵蓋響度、音色等性質；count_or_relation 涵蓋數量、相對距離與背景位置；scene_context 涵蓋場所與情境推斷；source_or_event 涵蓋聲源及事件辨識。標籤描述提問內容，不能單獨判定模型實際依靠哪一項聲學線索。

### A 線：獨立錄音驗證

在已準備好的 cml30 環境執行下列命令。保留原始 48 段訓練與 32 段 pilot 驗證錄音，從官方 val 其餘合格錄音各取一題一致 yes、一題一致 no。使用既有六個 checkpoint 做推論，逐模型寫入結果，全部完成時產生 summary.json。官方 test 保留。

```bash
.venv/bin/python prepare_clotho.py --fresh-val
.venv/bin/python -u bottleneck.py fresh --clotho --out fresh-capacity
```

### 原始模型與聲音置換對照

沿用 fresh_val.json 內相同的題目、選項及音檔。原始模型依序評估純文字、完整音訊以及非配對音訊。置換用 seed=17 將錄音打亂後循環平移，同一錄音的兩題共用 donor，每段音訊被使用一次。置換後仍按原始問題的原標籤計分，因此觀察的是配對聲音能帶來多少額外正確答案。其他錄音偶爾也可能符合該題。

```bash
.venv/bin/python -u bottleneck.py controls --clotho --out fresh-controls
```

將 fresh-controls 下四個 JSON 放入本機 phase2/fresh-controls，執行 `python analyze_controls.py`（NumPy）會生成逐題型 metrics.csv 與配對 contrasts.csv。yes/no recall 分別以各自正解數為分母；balanced accuracy 是兩者的平均。差異區間以錄音為單位配對 bootstrap，條件在本次三個固定訓練 seed 與單一 donor 排列。

## Track B: question-guidance grid

Prepare the extended manifest (adds `val_extra` and a 768-question `train_large`; `manifest.json` is unchanged) and Jianbin's shared `fresh_val.json`:

```bash
.venv/bin/python prepare_clotho.py --extended
.venv/bin/python prepare_clotho.py --fresh-val
```

`guidance_grid.sh GPU "K..." "SEED..." [OUT_ROOT] [TRAIN_SPLIT] [STEPS] [ARMS]` trains an audio-only parent per K and seed, then warm-starts each arm from it: `audio`, `add` (original), `gated` (unit-normalized question term with a zero-init tanh gate), `gatedc` (gated, centered question embeddings), `gatedh`/`gatedch` (frozen-LM layer-16 hidden state). Features are cached under `cache/features`; finished runs are skipped. One GPU fits one run (16 GiB peak).

```bash
bash guidance_grid.sh 0 "1 4 16" "17 18 19"                                         # 96 training questions
bash guidance_grid.sh 1 "1 4" "17 18 19" runs/guidance-large train_large 1536 "audio gated gatedc"
MODE=eval bash guidance_grid.sh 0 "1 4 16" "17 18 19" runs/guidance train 192 "audio add gated gatedc gatedh gatedch"
.venv/bin/python bottleneck.py probe --clotho --conditioned --condition gated --center-question --k 16 --seed 17 \
    --out runs/guidance/k16-s17-gatedc --manifest data/clotho/manifest_extended.json \
    --extra-manifest data/clotho/fresh_val.json --extra-split val --feature-cache cache/features
python export_guidance.py      # writes phase2/guidance-v1 from runs/
python compare_guidance.py     # --grid large, --split val, --probe
```
