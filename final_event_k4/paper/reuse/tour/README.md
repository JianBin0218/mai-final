# An offline tour of the audio memory study

Open [start.html](start.html) locally. Select the language, model, first question and follow-up. Compare Early 4-bit with Rebind to see the effect of changing just the question supplied to the writer. Both models, six fits, both answer layouts and two prompts at each stage come from saved scores. The opening example was chosen after evaluation. The summaries use all 80 primary source groups.

The panel beneath the main comparison asks whether simulation noise changes the verdict. A [portable checker](exact.py) rebuilds the decision from the 80 groups of saved answers in the evidence browser. Its [integer calculation](EXACT.md) uses the complete empirical resampling distribution. It gives the same decisions as the paper's 20,000 draws, including when resampling the six writer fits. The [full result](exact.json) and the checker travel with the kit.

The Git checkout also includes a [separate numerical check](check_distribution.py). It starts at the study's arrays, checks 5,760 individual group-by-fit counts against the kit and uses Fourier convolution with all 46,656 ordered fit draws to check 32 interval endpoints. This optional check uses NumPy and takes a few seconds.

```sh
taskset -c 0-3 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 final_event_k4/paper/reuse/tour/check_distribution.py
```

The [checklist](tour.json) gives the hashes of the compact presentation ZIP and each file inside. To recreate the ZIP from the repository root on Linux, use only the Python standard library.

```sh
taskset -c 0-3 python3 final_event_k4/paper/reuse/tour/build.py
```

Extract `audio-memory-tour.zip` to one folder and open `START.html`. Keep the two PDFs side by side for the companion links. Local PDF viewers may request permission before following a link to a second document. The HTML uses offline data and does not require a server. No recording or model weight travels with this kit. The full evidence browser has optional playback controls that require a separate local cache. For the code and raw scores, see the [reproduction guide](../REPLAY.md).

With Playwright and Chromium installed, use `taskset -c 0-3 python3 final_event_k4/paper/reuse/tour/verify.py` to test a clean extraction, both languages, every displayed decision, both sets of lower endpoints and the four links to the detailed viewer. The ZIP is generated locally and excluded from the Git checkout.
