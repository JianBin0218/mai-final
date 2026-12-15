# Four acoustic inputs per question

The [course paper](../paper/submission/report.pdf) tested whether an audio memory that costs the same as four BF16 vectors can support follow-up questions. It worked with 256 or 51 acoustic inputs to a frozen model. The shorter choices on familiar names were 128 and eight. The original four-position versions lost too many original answers.

Here the constraint applies twice. Store exactly 32 KiB on Qwen2-Audio or 28 KiB on MiDashengLM. For each question give the language model four acoustic embeddings in one call. The memory may use features of the recording at ingestion. It has no access to the question at that time.

[Development plan and decision criteria](PLAN.md) · [Source selection](evidence/parents.json) · [Single-record interface](record.py) · [CPU tests](test_cpu.py)

## What is learned

Each recording has a duration of 10.25 seconds. Encode a temporary four-bit record with the existing training-only projection. For a frame let z be its whitened, quantized and restored coordinates. For each of four slots score all frames with a learned linear functional of z. Give frames inside that slot's temporal quarter a logit bonus of four. Take a softmax, average the unwhitened coefficients, undo the projection and apply one learned gain and offset per output dimension per slot. The record holds these four BF16 vectors in time-slot order, in little endian. It has no header. Its width and the fixed timing convention belong to the model.

Training uses the native binary answer loss on a frozen decoder. A comparison arm lets the current stem modulate the four queries while leaving feature values untouched. Its read step scans every coefficient of a saved four-bit file. The fixed arm receives a constant in place of the stem. The frame key projection and constant query can then be multiplied together once. The [compiled writer](fixed.py) needs just four linear functionals and the gains and offsets in addition to the shared projection. The four-bit file is temporary and can be discarded after conversion. The study keeps both representations on disk solely to run comparisons.

| Model | Frame count | Active coordinates per frame | Shared learned floats after folding | Stored bytes per clip |
|---|---:|---:|---:|---:|
| Qwen2-Audio | 256 | 256 | 33,792 | 32,768 |
| MiDashengLM | 51 | 1,056 | 32,896 | 28,672 |

The input to the reader is one memory plus one suffix in one option order. It uses the frozen model weights, [midpoint rotary positions and proportional attention](../reuse/positions.py) of four equal time regions. The indices are spaced apart. No missing acoustic embeddings are evaluated. A development ablation uses consecutive positions and the default causal mask.

## Why a fixed writer can be folded

For a particular slot write the training score before its temporal bonus as the inner product of a 64-dimensional query and a linear key map applied to z, divided by eight. When the query is constant, associativity moves the key map to the query. The remaining inner product has one coefficient per input coordinate. This is exact over real numbers. See the [numerical and serialization checks](check_fixed.py) for what rounding can change.

For the stem-dependent comparison, equality of the pooled means has a stronger implication. For a single recording let a and b be the two softmax distributions obtained with scorers u and v and the same prior. Let μ denote the weighted mean of z. Subtracting the two log-softmax equations and summing against a − b gives

$$
D_{KL}(a\Vert b)+D_{KL}(b\Vert a)=(u-v)^\top(\mu_a-\mu_b).
$$

The normalizers cancel because both distributions sum to one. Equal means imply zero symmetric divergence and hence identical weights. With nonzero scales, independent basis columns and nonzero gains, the same holds for the slot output before BF16 rounding. Different allocations of attention cannot in general be replaced by a single vector while preserving that exact representation. Correct answers require much less. Training a separate static writer tests whether one representation will suffice for the decisions.

## Cost of a request

The audio encoder runs once per recording. Both methods below start with the same temporary four-bit projection. Its dense matrix product costs $TDr$ multiply-accumulates (MACs). The shared transform file contains the FP32 center, 1,056 basis vectors and their scales. Qwen uses only the first 256. The weights and transform of Fixed can stay at ingestion. The alternative Cued needs both its weights and the active transform at the requesting machine.

| Per-record or per-question cost | Qwen2-Audio | MiDashengLM |
|---|---:|---:|
| Creating the projection, once per recording | 268,435,456 MACs | 193,019,904 MACs |
| Fixed pooling and reconstruction, once per recording | 4,718,592 MACs | 15,569,664 MACs |
| Fixed, frame coordinates rescanned per question | 0 | 0 |
| Cued, frame coordinates decoded per question | 65,536 | 53,856 |
| Cued selection and reconstruction per question | 8,978,432 MACs | 19,043,456 MACs |
| Cued, learned selector and affine parameters | 311,808 | 326,144 |
| Either method, acoustic positions per question | 4 | 4 |

For Fixed the three products are scoring, pooling and basis reconstruction, giving $8Tr+4rD$ MACs. Cued uses a 64-dimensional projection of a stem, frame keys, four attention rows, pooling and reconstruction, giving $64D+64rT+256T+4Tr+4rD$. These counts cover matrix products outside the encoder and decoder. The conversion also unpacks nibbles, restores signed squared coefficients, scales coordinates, adds four quarter priors, takes four length-$T$ softmaxes, applies a per-slot affine map and rounds $4D$ numbers to BF16. Cued sums and normalizes token embeddings, computes gated queries and uses the same temporal and affine operations. Both readers construct a short position array and attention mask. All reported reader timings include these operations where needed and synchronize the GPU. Clip encoding, disk access, model loading and tokenization of cached prompts are outside the request timer.

## One recording

Use the repository's configured model environment and [original feature interface](../reuse/INTERFACE.md). The writer and the model must match. A frame file and a four-vector file have the same size, so keep their filenames distinct. The example uses one fit (17) without an ensemble. The remaining seeds are 23, 41, 53, 67 and 79.

```sh
q=final_event_k4/four_query
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Start from previously stored four-bit Frame bytes, using just CPU.
taskset -c 0-3 .venv/bin/python -B "$q/record.py" qwen convert four.bin frame.bin
taskset -c 0-3 .venv/bin/python -B "$q/record.py" qwen inspect four.bin
# Or start from one 10.25-second mono recording, writing to a different file.
taskset -c 0-3 .venv/bin/python -B "$q/launch.py" record qwen write other.bin example.wav
# In a fresh process, after removing access to the waveform.
taskset -c 0-3 .venv/bin/python -B "$q/launch.py" record qwen ask four.bin \
    "Can you hear typing on a keyboard?" "Can you hear an engine running?"
```

The command refuses to overwrite a file. It prints the scores of A and B. Option A wins ties. The default first option is Yes. Pass --layout 1 to reverse the two options. The controlled test uses both orders independently. No previous question enters the record or the next call.

## Data and scope

The original 192 mixtures come from 48 ESC-50 templates. The larger training sets add 1,152 mixtures from 841 other historical ESC-50 parents. [The manifest](training_sources.json) gives the Git blob of each source. No new combination of target classes is introduced. Repeating the original 192 seven times provides identical label sequences, updates and schedules. A second control keeps the temporal bonus fixed and trains only gains and offsets. Comparing a trained selector with a different cue measures cue use within one set of weights.

The 32 FSD50K development quartets are previously analyzed recordings. The new proposal has 80 quartets with 320 different parents and uploaders, 26 familiar names and untrained cross-half combinations. Known parent IDs from earlier work remain excluded. An uploader from an unrelated historical project can appear in this proposal. Twelve whole quartets also meet the earlier, broader uploader ban. The previous 80 familiar and 64 withheld-name groups are retrospective. The task has two non-overlapping five-second slots. Results on human questions elsewhere in the project pertain to the earlier, longer reads.

## What is compared

Choose the expansion and the stopping epoch once for the fixed writer using seed 17 on development. Compare the same recipe with the current stem modulating the selector, the same selector cued with either previous stem from the other time slot, the same initialization with a constant cue, and a refitted gain and offset with no learned attention. Two further controls at that exact epoch separate training exposure from variety. Comparing full-length additional recordings with seven repeats of the originals measures the effect of additional training sources. Comparing crops with those same full-length recordings measures the effect of duration. The original Matched writer is the retention reference. Its training budget differs from the new writer's.

Each score is an arithmetic mean of the six individual fits. A deterministic comparator contributes one answer per layout. The closed-vocabulary centroid rules know the two halves, match the maximum cosine to a training prototype, and do not invoke a language model. Their one answer is copied across layouts for bookkeeping. All native readers decide A or B separately for each order, with ties awarded to A. The two bootstrap summaries use the same 20,000 resamples of whole source quartets. The second summary also samples six fit indices with replacement and keeps that selection fixed across all quartets and conditions in a draw.

**Earlier length selection.** The earlier study [bounded the loss over all possible orientations of the two names in each slot](../reuse/retention.py). We compute that quantity as a diagnostic after selection, keeping its original diagonal decisions. The first experiment and the later rerun used for selecting a length disagree on 26 of 6,144 Qwen development choices and 192 of 6,144 MiDashengLM choices. The training target uses the first archive. Both versions of the loss bound are retained. On each new quartet every method uses the same reference. This check cannot change which training recipe goes to confirmation.

## Replay

Use Python 3.10 with NumPy 2.2.6 from the repository root. The CPU unit test exercises the assignment extremes, all four possible slot orientations on random quartets, both orders including ties, and independent implementations of the paired and crossed bootstrap. The full replay checks the source manifests, all per-fit choices and every reported interval in the four-vector study.

```sh
q=final_event_k4/four_query
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0-3 python3 -B "$q/test_cpu.py"
taskset -c 0-3 python3 -B "$q/replay.py"
```

See [the exact selection and tests](PLAN.md). The local directory `build/` holds temporary files including waveforms, feature packets, unreleased checkpoints, logs and raw four-vector records. It can be omitted when replaying saved results.

<details>
<summary>Retrain and collect new scores in a separate working copy</summary>

A GPU run requires the original [pinned model revisions](../coupling/fit_design.json), local model environments and the [earlier feature caches](../paper/reuse/REPLAY.md). In particular, keep the 192 training and 128 development tensors in `final_event_k4/cache/reuse/features/{model}/{train,dev}`, plus the historical familiar and unseen four-bit records in `final_event_k4/cache/reuse/records/{model}`. Point `EXTRA_ESC_DIR` at the ESC-50 audio directory. The [source list](training_sources.json) fixes the Git blob and class of each additional source. The [decoded audio digests](training_pcm.json) add 671 distinct fingerprints to the 5,309 preexisting entries. The [parent list](evidence/parents.json) fixes each FSD50K source before downloading the new audio. The public score replay above needs none of these waveforms or model installations.

Run the following from the repository root in a working copy with an empty `four_query/build`. The last stage writes a new copy of the evidence. Keep the published results separately. The launcher holds one lock across the model process, checks the account's other GPU jobs and exposes a single physical card. The code below uses Bash.

```bash
set -euo pipefail
q=final_event_k4/four_query
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
research_python() { taskset -c 0-3 .venv/bin/python -B "$@"; }
reader_job() { research_python "$q/launch.py" "$@"; }

research_python "$q/expand.py" --render --varied
reader_job pack qwen,dasheng
reader_job screen qwen,dasheng frame
schedule=(--extra --epochs 6 --lr 0.0004 --bias-lr 0.004 --batch 24)
reader_job screen qwen,dasheng wider "${schedule[@]}"
reader_job screen qwen,dasheng varied "${schedule[@]}" --varied --check-cues
research_python "$q/selection.py" qwen dasheng
for m in qwen dasheng; do
    reader_job replicate "$m" fixed
    research_python "$q/serialize.py" "$m" dev --arms fixed
    reader_job timing "$m"
    reader_job trials "$m" dev --arms fixed
done
research_python "$q/screen_result.py"
research_python -c 'import json; assert json.load(open("final_event_k4/four_query/build/screen.json"))["advance"]'

research_python "$q/new_audio.py" --download --render
for m in qwen dasheng; do
    reader_job fresh_encode "$m"
    reader_job replicate "$m" current repeat prior alternate
    research_python "$q/serialize.py" "$m" dev fresh familiar unseen
    reader_job trials "$m" dev fresh familiar unseen
    reader_job trials "$m" dev fresh familiar unseen --arms current
    research_python "$q/collate.py" "$m"
done
research_python "$q/replay.py" --out "$q/results.json"
```

A newly trained model or different device can change BF16 scores and some A/B decisions. The stored tables always use the decisions after folding the writer, serializing the vectors and reloading them. The separate single-question audit sends one sequence per call. The paired metric gives credit only if both sides of the sound change are correct in the same option order. It never takes the more favorable order.

</details>
