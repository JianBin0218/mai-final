# Course exhibition

[Course paper](../submission/report.pdf) · [A0 portrait poster](../reuse/poster.pdf) · [Three-minute guide](speaker.html)

Open `START.html` after extracting the demo ZIP. The quick guide has a language switch and prints on one A4 page per language. All displays replay saved decisions. The examples were selected after scoring.

| Bundle | First screen | Intended use |
| --- | --- | --- |
| `audio-memory-demo.zip` | Switch the initial question and inspect the paired answers | Offline presentation with the paper, poster, talk guide and archived scores |
| `audio-memory-demo-local.zip` | Listen to two recordings before revealing the answer | Private on-device demonstration with six original mixtures, kept outside version control |

The second bundle links to the first interactive comparison through **Study results**. Use the first bundle when the original WAVs are unavailable. The [technical companion](../reuse/tour/README.md) retains the longer report and the standalone statistical checks.

Run `python3 -B final_event_k4/paper/showcase/kit.py` from the repository root to rebuild the standard copy. When the private listening page has already been generated with [listen.py](../reuse/listen.py), add `--local` to build both. The optional [browser check](check.py) takes the same flag and needs Playwright with Chromium and PyMuPDF. It tests both languages offline, follows the relative file references, confirms A0 and A4 page dimensions and verifies the displayed judgments against the audio demo's saved logits.
