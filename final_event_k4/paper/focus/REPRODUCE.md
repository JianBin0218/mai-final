# Reproducing the audio-memory paper

Start with [memory.pdf](memory.pdf). The main text is five pages, followed by references and three short appendices. [PLAN.md](PLAN.md) is the dated, retrospective analysis plan in Chinese. Both component studies had been seen before this comparison was defined. No new recordings were collected and no model was fitted for the linkage.

## Portable replay

Use the extracted directory with Python 3.10 and NumPy 2.2.6. The replay needs no model, audio, project checkout, pandas, PyTorch or GPU. In a Linux shell, these commands verify the distributed files, recompute all linked point estimates and intervals, and regenerate the LaTeX tables.

```sh
sha256sum -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I replay.py
python3 -I tables.py
```

Expected ESC-50 flip gaps are 82.4 and 77.2 percentage points for Qwen and MiDashengLM. DESED gives 53.0 and 75.3. The replay checks all four paired donor inventories, 12 seed records, every linked estimate and interval, and the complementary-pair accuracy after centering.

To rebuild the paper, use pdfLaTeX and BibTeX from TeX Live with TikZ, the included CVPR style and bibliography style. Set `memory.tex` as the main file. No shell escape or Python step is required to typeset the included source.

```sh
pdflatex -no-shell-escape -halt-on-error memory.tex
bibtex memory
pdflatex -no-shell-escape -halt-on-error memory.tex
pdflatex -no-shell-escape -halt-on-error memory.tex
```

## Reading the files

| File | Contents |
|---|---|
| [linked.csv](linked.csv) | One eligible test state per row. The key is model, seed, domain, path and writer slot. Each model contributes three seeds times 252 ESC and 56 domestic states. |
| [seeds.csv](seeds.csv) | One summary for each model, seed and domain. Columns store fractions, including signed differences. |
| [linked.json](linked.json) | Frozen input and output digests, eligible counts and all linked estimates. Each interval contains the point estimate, 2.5th percentile and 97.5th percentile. |
| [evidence.json](evidence.json) | Audited summaries of the full behavioral, intervention, centering, format, model and adapter controls, plus raw linked counts. These reconstruct the historical tables. Independent reanalysis of those controls requires the original study records. |
| [tensor_audit.json](tensor_audit.json) | SHA-256 bindings to the source models, score tables and arrays, plus the direct Qwen numerical verification. |
| [replay.py](replay.py) | Independent NumPy implementation from the exported rows. |
| [tables.py](tables.py) | Renders all numeric tables and figure coordinates from the audited summaries. |
| [linked.py](linked.py), [audit.py](audit.py), [build.sh](build.sh) | Source-level replay for the full project checkout. The portable archive omits original recordings, model weights, latent tensors and historical per-trial logs. |

### Stored evidence

Each quartet crosses the ground-truth presence of two events. The fields `old` and `new` are the respective labels. The donor shares both question stems and the second label, with the opposite first label. The two SHA-256 fields identify the native experiment's intact and transplanted float32 states before conversion to the backbone precision. The `original`, `transplant` and `sham` fields with suffix 0 or 1 record native answers for the second event in each letter order (1 means yes). An exact tie selects the first option. The figure on page 1 uses Qwen, seed 17, ESC group 0, test-00-02.wav, writer 0.

For the linear classifier, `coordinate` is the original projection relative to the training midpoint. `shift` is the donor's projection minus the recipient's projection. `weight_dot_axis` is the dot product of the fixed target weight with the training direction. Add `shift × weight_dot_axis` to `ridge` to reproduce `transplanted`. Subtract `coordinate × weight_dot_axis` from `ridge` to reproduce `centered`. All decisions use a strict positive threshold. `pooled` uses a separate fit on temporal means of the audio features.

The native decision change is averaged over the two layouts before subtracting the linear decision change. Resample whole source quartets with replacement, keeping every fixed seed in each quartet. Compute a ratio of the resampled sums and counts to preserve the weight of each eligible memory. The 10,000 draws use NumPy's default generator seeded with 20261212. The resulting intervals describe source variation conditional on the fitted models and selected prompts.

Native decisions are archived forward passes. Both linear scores after manipulation use the algebraic update. Qwen also has a direct numerical check on the original cached arrays. All edited hashes matched, and direct evaluation of all 1,848 eligible transplanted and centered scores gave the same classifications. For MiDashengLM, 924 original hashes matched across the two experiments. Per-element rounding of edited float32 arrays could not be rechecked for that model.

## Source-level replay in the original worktree

The following commands assume the original checkout, its local data, the prior uncommitted study records and its virtual environment. The git commit alone is insufficient. Python 3.10.12, NumPy 2.2.6, pandas 2.2.3, PyTorch 2.5.1 and TeX Live were used. Invoke the scripts by file path to avoid importing the repository's unrelated `bottleneck.py` in an interactive pandas session.

```sh
bash final_event_k4/paper/focus/build.sh
bash final_event_k4/paper/focus/build.sh audit
bash final_event_k4/paper/focus/build.sh deep /absolute/path/to/query_transfer/single_clip
```

The first command builds only the PDF. The second rebuilds the joins from archived logits, axes and decoder banks, checks previous controls, repeats the independent NumPy replay, and builds the paper. The third also requires the original Qwen single-clip arrays for seeds 17, 23 and 41 and verifies 800 audio file hashes, covering 320 ESC, 128 DESED, 160 equal-level UrbanSound8K and 192 FSD50K files. A missing or inconsistent source stops the audit. The workstation launcher hides GPUs, binds tasks to CPU cores 0–3, limits numerical libraries to a single thread, uses a lock, waits for each child to exit and writes its PID and exit status in `build/`. There is no polling queue.

In the ZIP, `protocols/` contains the archived study specifications. In the worktree, the same files live under `final_event_k4/`, including `query_transfer/`, `third_model/readout/`, `decision_axis/`, `axis_neutral/`, `answer_format/` and `repair/`. Historical protocols describe their original experiments. The only new analysis is the linked test in [PLAN.md](PLAN.md).

