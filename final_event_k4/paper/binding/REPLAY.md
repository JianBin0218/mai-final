> These instructions are for the [earlier intervention archive](binding-replay.zip). Extract the ZIP and start in the folder containing its README. For the current study, see the [reproduction guide](../study/REPLAY.md).

# Is a Decision in Audio Memory Bound to the Sound It Describes?

[Read the manuscript](binding.pdf) · [Frozen protocol](../../answer_binding/PROTOCOL.md) · [Exact prompts](../../answer_binding/design.json)

This archive contains the complete per-quartet logits for the **within-recording** study. It also includes the earlier study's numerical summaries for context. It contains no sound files, model weights or raw hidden-state arrays. Earlier behavioral results require the original checkout for trial-level reanalysis. The project used these recordings before designing the within-recording comparisons.

## Reproduce all new estimates

Use Python 3.10 with NumPy 2.2.6. No model, GPU, pandas or PyTorch is needed for replay. From the directory containing this file, run the following commands with assertions enabled.

```sh
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 final_event_k4/answer_binding/test_metrics.py
python3 final_event_k4/answer_binding/analyze.py
python3 final_event_k4/answer_binding/audit.py
python3 final_event_k4/answer_binding/margins.py
python3 final_event_k4/paper/binding/make_tables.py
```

The last command rebuilds all tables and figure coordinates for the new study. To compile the paper separately with TeX Live, enter the paper directory.

```sh
cd final_event_k4/paper/binding
pdflatex -no-shell-escape -halt-on-error binding.tex
bibtex binding
pdflatex -no-shell-escape -halt-on-error binding.tex
pdflatex -no-shell-escape -halt-on-error binding.tex
```

The Linux workstation launcher `bash final_event_k4/paper/binding/build.sh replay` runs all steps on CPU cores 0–3. The source verification option `sources` requires the full original checkout, audio, axes and trained probes. The GPU scripts are provided as methodological records. They depend on the project environment and shared device lock.

## Interpretation and file layout

The model folders contain 32 ESC and 40 Urban JSON files apiece, compressed with gzip. Each holds four clips with full audio scores and the scores of 12 canonical memories (four event questions by three seeds). A prompt key gives the task, target and layout. Layout 0 assigns A to yes, or to the first named sound in an identity question. Layout 1 reverses the alternatives. Each score is an ordered pair of logits for A and B. A tie selects A. Each prompt is independent.

A writer index of 0 or 1 addresses the first source slot. A writer index of 2 or 3 addresses the other slot. Toggle the low bit of the writer index to find the donor, keeping the clip and seed fixed. The primary endpoint uses the two questions in the other slot. Source labels reflect construction, with no exhaustive annotation of background sounds.

For each state, `coord` contains the projections relative to the frozen training midpoint under the three writing templates. Only the canonical writing state receives an intervention. `shift` is the signed move on the first-answer direction and `control` is the signed move on the orthogonal control direction. `hashes` identifies float32 arrays before the native reader's bfloat16 cast. `ridge` contains original, edited, sham and centered linear scores, computed directly from those arrays for exact trained targets. Positive means present.

- `summary.json` records raw counts, coverage, confidence intervals, controls and per-seed point estimates. Intervals are point, lower and upper, in fractions. The movement length is in representation units.
- `trials.csv` is generated on replay. The rows repeat each state for both layouts. Do not treat these rows as independently sampled recordings.
- `groups.csv` and `recount.json` come from a separate integer count of changes in the number of yes answers. The direction breakdown and non-tied sensitivity check are additional descriptive audits.
- The exploratory [margin analysis](../../answer_binding/MARGINS.md) uses the same logits and both option layouts. Its results appear in each model's `margins.json` file.
- `audit.json` additionally reports the source-level verification of the direct ridge evaluations against the corresponding linear updates. It is supplied as a record of the original run.
- `complete.json` binds every compressed group to its checksum and the frozen design. The design binds source audio, prompts, writer checkpoints, training-only directions and decoder banks.

The primary gap subtracts the equal-length sham rate from the transplant rate. Both arms require two initial decisions to agree with the writer label, followed by two opposite decisions. All trials enter the denominator. Group bootstrap draws share seeds, donors and layouts. Urban draws preserve fold membership. Summaries use the ratio of sums for unequal readout coverage. The fixed seeds and prompt selection limit the inference. Any conclusions about understanding negation require the separate full-audio competence checks in the protocol.

