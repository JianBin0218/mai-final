# Is a Decision in Audio Memory Bound to the Sound It Describes?

Multimodal AI Final Project

[Paper and appendix](study.pdf) · [A0 poster](poster.pdf) · [Individual responses](explorer.html) · [中文口頭說明](PRESENTATION.md) · [研究摘要](../../coupling/README.md)

The main experiment changes how writing memories are assigned to correct reader labels. It tests unedited states on separate sources. The original within-waveform intervention is replicated separately on the same new test recordings. The public audio is recoverable by manifest and is excluded from the archive.

- The [results sheet](../../coupling/results.csv) contains estimates and 95% intervals in points. The [data guide](../../coupling/DATA.md) describes each outcome and the underlying records.
- The [primary plan](../../coupling/PROTOCOL.md) and [run history](../../coupling/RUN_LOG.md) separate design choices, diagnostic additions and interruptions.
- The [reproduction guide](REPLAY.md) covers score replay, paper compilation, audio verification and optional model inference.

To verify the archive and regenerate the results from saved responses on Linux with Python 3.10 and NumPy 2.2.6, run these commands from the folder containing this file.

```sh
sha256sum -c SHA256SUMS
bash final_event_k4/paper/study/build.sh cpu
```

To include both PDFs in the rebuild, use `bash final_event_k4/paper/study/build.sh replay` with TeX Live, BibTeX, XeLaTeX and Lato fonts installed. The ZIP is a snapshot. Keep an unmodified copy for file verification.
