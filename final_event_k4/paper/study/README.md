# Is a Decision in Audio Memory Bound to the Sound It Describes?

Multimodal AI Final Project · 2026

[Paper and appendix](study.pdf) · [A0 poster](poster.pdf) · [Interactive responses](explorer.html) · [中文講稿與答辯](PRESENTATION.md) · [中文研究摘要](../../coupling/README.md) · [Reproduction guide](REPLAY.md)

We ask whether a memory written for one sound steers answers about another sound in the same recording. No earlier reply is available. We change the assignment of memories to correct training targets, then measure unedited answers on new source recordings. We also repeat a separate test on earlier writers, swapping one projection between two memories of the same audio.

## Reading the paper

- The first example uses an archived Qwen2-Audio decision. The primary test uses 64 different groups of FSD50K recordings, each containing four distinct sources. No example was selected for scoring based on model performance.
- Figure 3 and the first two tables report the sign reversal and its cost. A zero score allows perfect, constant or canceling responses. Check recognition separately.
- The original three checkpoints per model and the fresh six per training condition are separate. A direction estimated for a particular checkpoint can have a large effect there and transfer poorly to another checkpoint.
- [Primary protocol](../../coupling/PROTOCOL.md) · [Study records and data dictionary](../../coupling/DATA.md) · [Results table](../../coupling/results.csv) · [Execution history](../../coupling/RUN_LOG.md)

## Explore the actual replies

Open [the first group](explorer.html#model=qwen&dataset=FSD&group=0&timing=seq&seed=17&layout=A&slot=0&sources=00&arm=Oppose&state=0&lang=en&compare=1) in a browser. Keep the cat recording fixed and switch between an engine and footsteps. The comparison holds the question columns in fixed text order. The response matrix above it puts the included writing candidate first. Select Original and a seed from 17, 23 or 41 to see what happens under a projection swap or its equal-length control. Bookmark the page to preserve the current case.

The file works offline and contains both models' choices on all 640 controlled waveforms. The aggregate graph uses the complete corresponding corpus and timing, including all seeds and both layouts. Editing a single displayed memory leaves those estimates unchanged. Local playback requires the corresponding audio files. See [REPLAY.md](REPLAY.md) for restoration.

## Source files

- [study.tex](study.tex) combines the CVPR manuscript, [references](study.bib) and appendix. The paper uses the supplied CVPR style files one directory above.
- [poster.tex](poster.tex) is the editable portrait poster, set to 841 × 1189 mm. [identity.tex](identity.tex) supplies the author line for both PDFs.
- [make_tables.py](make_tables.py) regenerates the tables, figure coordinates, first example and numerical statements. Edit the source sections and rebuild instead of editing generated tables.
- [explorer.py](explorer.py) and [explorer_template.html](explorer_template.html) build the bilingual viewer from the individual archived logits.
- [build.sh](build.sh) provides the CPU and typesetting entry points. [package.py](package.py) assembles the release and checks a clean rebuild, including a separate rendering of each PDF page.
