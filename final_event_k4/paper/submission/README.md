# When to Bind a Question to Audio Memory

The GitHub checkout uses four score archives. The course ZIP builder expands them automatically. Before running the underlying technical study directly, run `python3 -B restore_scores.py` from the repository root.

[Course paper](report.pdf) · [Source](report.tex) · [A0 poster](../reuse/poster.pdf) · [Bilingual tour](../reuse/tour/start.html) · [Technical report](../reuse/reuse.pdf) · [Package checks](release.json)

Read **report.pdf** for the course paper. Pages 1–8 cover the research question and results. Pages 9–10 are references. Each remaining page answers one question that might arise when checking the work. All cross-references resolve within the PDF.

| Page | What to check | Evidence |
|---|---|---|
| 11 · A | Training, data selection and reuse | [Assignment design](../../coupling/PROTOCOL.md) and [transfer design](../../reuse/PROTOCOL.md) |
| 12 · B | How answer patterns bound paired success | [Derivation](../../reuse/BOUNDS.md) |
| 13 · C | What fits into 32 or 28 KiB | [Adaptive encoder](../../reuse/adaptive.py) |
| 14 · D | Effects of coding and question timing across four readers | [Effect estimates](../../reuse/binding_effects.json) |
| 15 · E | Which answers were recovered and which reads can stop early | [Fresh recordings](../../reuse/FOLLOWUP.md) and [selective read checks](../../reuse/suffix_checks.json) |
| 16 · F | Position limits and equal-size Opus controls | [Position test](../../reuse/position_checks.json) and [waveform test](../../reuse/compact_checks.json) |
| 17 · G | Human questions and sensitivity to references | [Binary decision](../../reuse/field_decision.json) and [short answers](../../reuse/reply_decision.json) |

The [56-page technical report](../reuse/reuse.pdf) preserves the extended rate sweeps, caching experiments, full controls and retrospective label audit. Its section and table numbers belong to the earlier manuscript. The [evidence viewer](../reuse/explorer.html) exposes decisions and counterexamples.

## Rebuild the paper and package

From the repository root on Linux, use Python 3.10, pdfLaTeX and BibTeX with TeX Live's CVPR dependencies and TikZ. The source tree includes the CVPR style, bibliography style, archived measurements and writer figures. The new tables and opening example use only the Python standard library. Neither audio nor pretrained models are required.

```sh
p=final_event_k4/paper/submission
bash "$p/build.sh"
taskset -c 0-3 python3 -B "$p/bundle.py"
```

The build uses cores 0–3, hides CUDA, limits numerical libraries to one thread and waits on process termination. It saves each command's PID and exit code in `build/run.log`. It checks labels, page boundaries, citations and TeX warnings before replacing the PDF. The release used pdfTeX 1.40.22 and BibTeX 0.99d. The standard library can restore the pinned ZIP directly from a clean checkout using just the second command. Use the original tracked PDF for an exact ZIP match if your TeX version produces different bytes.

The local package is `audio-memory-final.zip`. The top level contains the course paper, a guide, a SHA-256 manifest and a `code` directory. It includes the study archive contents plus the source for the course paper. The ZIP is generated locally and excluded from Git. To recreate the study's estimates separately from recorded scores, follow the [CPU replay instructions](../reuse/REPLAY.md) in a fresh extraction.

## Verify independently

With PyMuPDF 1.28.2 installed, use the following to check fonts, destinations and page geometry, verify the archive against the [release receipt](release.json), extract it in isolation and rebuild the same PDF from the packaged inputs.

```sh
p=final_event_k4/paper/submission
bash "$p/build.sh" strict
taskset -c 0-3 python3 -B "$p/bundle.py" --check
```

The [evidence generator](evidence.py) verifies the original and same-file responses for Figure 1 against the saved logits. It checks the primary estimates against the independent integer recount and the complete empirical resampling decisions, enumerates all 512 grid and orientation combinations, and verifies that the counts of restored, displaced and other decisions recover each net change. Only the 20,000 prespecified bootstrap draws are used for the paper's reported intervals. For an intentional new package after changing the source, run the strict build followed by `bundle.py --release` with the same Python command.
