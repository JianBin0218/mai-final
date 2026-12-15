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
