# Code and frozen evidence

Run the commands below **inside `code/`**. This preserves the paths recorded in the study protocols, score files and training logs.

| Directory | What it contains |
| --- | --- |
| [paper/four](final_event_k4/paper/four/README.md) | Paper, timed bilingual guide, viewer and release checks |
| [../docs](../docs) | A0 poster, Typst source, printable talks and editable script |
| [four_query](final_event_k4/four_query/README.md) | Four-vector memory, equal-budget comparisons, the natural-recording study and saved results |
| [coupling](final_event_k4/coupling/README.md) | Training interventions that reverse the direction of first-question errors |
| [reuse](final_event_k4/reuse/DATA.md) | Earlier memory comparisons, source manifests and score formats |
| [score_packs](final_event_k4/score_packs) | Four compressed archives for the earlier evidence |

The other files supply locked inputs, reference fits and dependencies used by these studies. The [original project snapshot](https://github.com/JianBin0218/mai-final/tree/1fc8c796fedbadca089951f61eb511815012f3fd) includes the earlier exploratory work and superseded reports.

## Open the presentation offline

The checked-in PDFs and HTML files are ready to use. Keep the sibling `docs/` directory in place. From a fresh checkout, Python 3.10 can also produce two local archives using its standard library.

```sh
v=final_event_k4/paper/four
python3 -B "$v/bundle.py" --demo
python3 -B "$v/bundle.py"
```

Open `speaker.html` after extracting `audio-memory-four-demo.zip` from the paper directory. The larger `audio-memory-four.zip` includes code, archived scores, the poster source, the printable scripts and instructions. [release.json](final_event_k4/paper/four/release.json) records their hashes. Recreate both before changing a PDF or source file.

## Check the saved work

```sh
sha256sum -c SHA256SUMS --quiet
python3 -B restore_scores.py
```

Restoration checks the four packs and expands 12,221 files in place. It preserves matching files and stops on any mismatch. No audio, model download or GPU is needed. The expanded files stay out of Git. The [CPU replay instructions](final_event_k4/four_query/README.md#replay) use Python 3.10 and NumPy 2.2.6 on Linux.

To rebuild the paper and timed guide and verify the published poster, install PyMuPDF, NumPy and TeX Live with pdfLaTeX, TikZ and BibTeX. The build scripts use Linux CPUs 0–3. The [full guide](final_event_k4/paper/four/README.md#rebuild-the-display-and-course-archives) also covers the optional browser checks.

```sh
bash final_event_k4/paper/four/build.sh strict
```

The [data guide](final_event_k4/reuse/DATA.md) identifies source datasets. Repeating model inference or training requires separate access to those datasets, cached features and the pinned model revisions.
