# When to Bind a Question to Audio Memory

**Multimodal AI Final Project** · [Paper](code/final_event_k4/paper/four/report.pdf) · [A0 poster](code/final_event_k4/paper/four/poster.pdf) · [中文導讀](code/final_event_k4/paper/four/README.md) · [Methods and evidence](code/final_event_k4/four_query/README.md)

**Can a memory written for one question answer the next?** Two recordings start with the same laugh. Only the first has a knock. We ask about knocking in both recordings and count a pair as correct only when the model gets both answers right.

[![Qwen2-Audio misses the knock when the writer sees a question about laughter or breathing. The same writer gets both answers right when asked about knocking.](docs/knock.png)](code/final_event_k4/paper/four/poster.pdf)

This example was chosen after scoring. The [recorded decisions](code/final_event_k4/four_query/evidence/review/witness.json) show how two earlier questions with opposite correct answers can produce the same mistake. We [separate this effect](code/final_event_k4/four_query/mix_extension.md) from a tendency to follow or reverse the first question’s correct answer.

## Five-minute poster session

| For the session | Open |
| --- | --- |
| Print at 100%, A0 portrait, 841 × 1189 mm | [Poster PDF](code/final_event_k4/paper/four/poster.pdf) · [Editable PowerPoint](docs/editable/poster-editable.pptx) |
| Rehearse with the script, cue card and Q&A | [繁體中文 A4](docs/talk-zh.pdf) · [English A4](docs/talk-en.pdf) · [Editable Word](docs/editable/script-editable.docx) |
| Run the timer and inspect the saved answers | [Bilingual guide](code/final_event_k4/paper/four/speaker.html) · [Interactive examples](code/final_event_k4/paper/four/four.html) |

For the offline demo, open `speaker.html` in a browser after downloading the files. Keep it beside `four.html` and the two PDFs. The [packaging command](code/README.md) puts all four in one ZIP. The script ends at 4:40, leaving 20 seconds for pauses.

## What worked

**Fixed** stores four acoustic vectors before any question arrives. For each question a frozen reader gets those same vectors and the current question, with no replay or previous answer. The comparison uses a writer given the first question, selected from seven training mixes on development data.

| Follow-up pairs correct | Selected writer | Fixed | Difference in percentage points (95% CI) |
| --- | ---: | ---: | ---: |
| Qwen2-Audio · 32 KiB | 8.96% | **72.24%** | +63.28 [57.59, 69.01] |
| MiDashengLM · 28 KiB | 6.58% | **72.86%** | +66.29 [60.16, 72.41] |

The [controlled test](code/final_event_k4/four_query/mix_study.md) used 48 held-out FSD50K source groups, five fits per method and 10,752 question exposures per fit. Fixed met the five-point original-question retention margin against each selected writer. Against a writer trained only on original questions, Qwen’s retention remains uncertain. The [natural-recording study](code/final_event_k4/four_query/review_study.md) reports a separate evaluation.

## Reproduce or explore

[Start in `code/`](code/README.md) for the evidence, CPU checks and document builds. The public files omit audio, feature caches and foundation-model weights. [Earlier project stages, reports and team notes](https://github.com/JianBin0218/mai-final/tree/1fc8c796fedbadca089951f61eb511815012f3fd) remain available at their original paths.

The illustration uses FSD50K mixes. The knock is by [Paul Sinnett](https://freesound.org/s/413742/) ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). The laugh and clap are CC0.
