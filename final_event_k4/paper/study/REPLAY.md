# Reproducing the study

Run all commands at the checkout or archive root, the directory containing `final_event_k4`. The [paper](study.pdf), [poster](poster.pdf), [offline response viewer](explorer.html), [data guide](../../coupling/DATA.md) and [protocol](../../coupling/PROTOCOL.md) are included. The response viewer is a single local HTML file, with English and Traditional Chinese controls. Its decisions work without audio or a network connection. With restored clips in the original directory structure, its playback button opens the corresponding local file.

## 1. Replay from archived scores

Analysis uses Python 3.10 and NumPy 2.2.6. Leave Python assertions enabled. No PyTorch, sound files, network access or GPU are required. A Linux host with Bash, util-linux, CPU cores 0–3, and standard hash utilities can use the wrapper directly. Set `STUDY_CORES` to a valid set of up to four cores if the host has a different affinity mask. The wrapper uses `.venv/bin/python` when present, otherwise `python3` on PATH.

```sh
# Check an unmodified extraction before rebuilding.
sha256sum -c SHA256SUMS
bash final_event_k4/paper/study/build.sh cpu
```

The wrapper checks the original candidate inventory, training schedules and saved fits, then recomputes all reported estimates, including grouped confidence intervals. Independent code recounts outcomes and checks waveform-pair identities. It regenerates the numerical LaTeX fragments and HTML viewer. Status and full output go to `final_event_k4/paper/study/build/`.

The corresponding commands without the wrapper are below. Disable GPU access and use a single thread for the numerical libraries. The project workstation additionally uses `taskset -c 0-3` for all processes.

```sh
set -eu
unset PYTHONOPTIMIZE PYTHONPATH
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=final_event_k4/coupling
p=final_event_k4/paper/study
for name in verify_inputs verify_reference test_metrics replay domestic_results recount source_change index_results precision
do
    python3 "$d/$name.py"
done
python3 -I "$p/make_tables.py"
python3 -I "$p/explorer.py"
```

The six original writers, directions and readout banks are frozen inputs to this study. `verify_reference.py` reconstructs each original 384-step schedule from the archived training metadata, checks the original run and direction manifests against the checksums fixed before training, and connects each 49-class bank to its writer. The earlier fit routines are included as provenance. Their individual experiment entry points use historical corpora that are outside this release.

The score replay compares stored byte hashes for frozen inputs, checkpoints, raw responses and state archives recorded in each manifest. It can verify the per-trial outputs of the precision audit without loading the full states. Rechecking the floating-point states themselves requires the separate cache described below. Exact numerical reproduction uses the stated versions. Other BLAS implementations can change the final decimals of bootstrap quantiles.

## 2. Rebuild the PDFs

Use TeX Live with the Times text and math packages, TikZ, xfp, BibTeX, XeLaTeX, and the Lato, Lato Semibold and Lato Black system fonts. The CVPR style and bibliography style are included. Both documents read `identity.tex`. Build with shell escape disabled.

```sh
bash final_event_k4/paper/study/build.sh replay
```

Use `print` to typeset both PDFs from the included numerical fragments. Use `tables` to rebuild tables, plots, viewer and PDFs from summaries. `paper` or `poster` typesets one file. The [release builder](package.py) also requires Ghostscript. It assembles a fresh archive, deletes generated summaries, numerical fragments, HTML and both PDFs in a temporary extraction, and runs a new replay. It verifies the regenerated data and HTML byte for byte and independently renders every PDF page for pixel comparison. A second ZIP assembled from identical source files must agree byte for byte. The release builder leaves the originals in place.

## 3. Verify or restore audio

The release includes file digests, candidate and selected metadata, source exclusion IDs and render parameters. Audio restoration requires NumPy, SoundFile 0.14.0 and the necessary network access. The training set uses the official pinned ESC-50 release. FSD50K and ESC-50 test data use each selected source URL in `sources.json`. The external check uses the original DESED public evaluation archive. Approximate free storage for audio and the compressed public archive is 3 GB. The recorded directory layout and exact filenames are used in integrity checks.

```sh
d=final_event_k4/coupling
taskset -c 0-3 python3 "$d/restore.py" all
taskset -c 0-3 python3 "$d/restore.py" --verify
```

Use `controlled` in place of `all` to restore only the audio for the response viewer. `--training-sources /path/to/ESC-50/audio` reuses a local copy when available. Files already present are checked before use. A missing or changed source stops restoration. The figure on the first page uses a previously archived example, for which we ship the original decisions, the envelope and the prior file hash. Its optional extraction script requires the earlier local ESC test clip.

The reproducible selection step is `verify_inputs.py`. It reselects from the frozen candidate pool, whose hash was recorded before downloading these sounds. It also verifies the public speech labels and reruns their selection. The original `sources.py` discovery step expects historical inventories and scans the pre-download filesystem for prior ESC clips. Running discovery in an already populated directory would count newly downloaded clips as old. The optional `verify_inputs.py --workstation-inventory` excludes this study's own downloads when reconstructing the historical view on the original workstation. The original worktree is also required to rerun every historical PCM exclusion check.

## 4. Optional model replication

The package contains all fresh writer parameters, the original writers and their frozen projections and ridge banks, and the training and scoring code. Foundation model weights and full state arrays are separate. The two backbones use different Transformers versions. Replication is a larger Linux GPU run. A compatible GPU, sufficient memory and local disk for both backbones, the data and approximately 11 GB of state arrays are needed. The dispatcher's original device policy uses NVIDIA compute capability 8.6 or 8.9 and at least 25,000 MiB of free GPU memory. The included adapter uses the same checks on machines with fewer than six devices.

Make a **new directory** so that a replication cannot overwrite or silently reuse the released predictions. Run one replication at a time. The following command copies input data and code only. Append `--reuse-fits` to copy all 60 new writers as well and skip fitting. The original six archived matched writers are always supplied inputs.

```sh
set -eu
work=/tmp2/$USER/audio-replication
taskset -c 0-3 python3 final_event_k4/coupling/prepare_run.py "$work"
cd "$work"
export TMPDIR="$PWD/final_event_k4/tmp" UV_CACHE_DIR="$PWD/final_event_k4/cache/uv"
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME="$PWD/final_event_k4/cache/hf" MAI_MODEL_DIR="$PWD/model"
export CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH PYTHONOPTIMIZE
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$HF_HOME"
taskset -c 0-3 uv venv --python 3.10 .venv
py="$PWD/.venv/bin/python"
taskset -c 0-3 uv pip install --python "$py" --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1+cu121
taskset -c 0-3 uv pip install --python "$py" -r final_event_k4/requirements-study.txt
dep="$PWD/final_event_k4/cache/dasheng_deps"
vision="$PWD/final_event_k4/cache/phi_deps"
taskset -c 0-3 uv pip install --python "$py" --target "$dep" --no-deps transformers==4.55.4
taskset -c 0-3 uv pip install --python "$py" --target "$dep" --no-deps --index-url https://download.pytorch.org/whl/cu121 torchaudio==2.5.1+cu121
taskset -c 0-3 uv pip install --python "$py" --target "$vision" --no-deps pillow==11.1.0
taskset -c 0-3 uv pip install --python "$py" --target "$vision" --no-deps --index-url https://download.pytorch.org/whl/cu121 torchvision==0.20.1+cu121
taskset -c 0-3 "$py" final_event_k4/setup_model.py
taskset -c 0-3 "$py" final_event_k4/third_model/fetch.py
d=final_event_k4/coupling
taskset -c 0-3 "$py" "$d/restore.py"
taskset -c 0-3 "$py" "$d/test_scoring.py"
taskset -c 0-3 "$py" "$d/replicate.py"
for name in replay domestic_results recount verify_states source_change index_results
do
    taskset -c 0-3 "$py" "$d/$name.py"
done
taskset -c 0-3 "$py" "$d/precision.py" --from-states
```

The device selector checks account-wide usage, acquires a file lock and waits for worker exits. At most one backbone process runs at a time. The stage log records physical GPU, PID and exit code. A completed fit or test group is checked before reuse. The replication command may be resumed in its own directory following an interruption. A change of device class, kernels or library versions can affect the activation hashes, including initialization checks. Use the original device class for a partial fit. We do not guarantee bitwise reproducibility of a new GPU run.

The optional `build.sh source` runs the complete CPU rebuild, including local audio, scoring tests, full-state verification and precision extraction in a checkout that already contains those caches. No network or model inference occurs in that mode.
