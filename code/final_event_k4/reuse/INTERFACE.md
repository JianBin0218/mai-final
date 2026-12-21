# Asking about a saved recording

The example uses one of the main two pretrained models per command. Run from `code/` in a configured environment with the pinned models. Local study jobs take a blocking account lock, check for other jobs and admit one physical GPU. Inspection and size reduction run on CPU with NumPy and never load a model. Never overwrite an existing file. The byte string is model-specific and version-specific.

## A recording once, independent questions later

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" write qwen session.bin recording.wav
bash "$a/memory.sh" inspect qwen session.bin
bash "$a/memory.sh" ask qwen session.bin "Can you hear someone breathing?" "Can you hear a dog barking?"
```

The writing command accepts a recording up to 30 seconds long. It does not accept a question. By default the reading command takes one or more self-contained English yes/no questions. It cannot refer to the input file, a past question or a past answer. Calls use a fresh decoder and answer the questions independently. The returned JSON includes raw option logits and the yes-minus-no margin. A tie selects A. The default layout uses A for yes. Use `--yes-last` to put yes second.

The default reader uses the fixed development choice for each model. Force `--rule direct` to pass the restored frames into the frozen reader, or `--rule rebind` to invoke the frozen writer with the current question first. The latter defaults to seed 17. `--seed` can choose another archived writer. The experimental `--rule calibrated` applies two global offsets estimated in development, one per option order. It is only defined for the full-size Direct record. Replace `qwen` with `dasheng` for MiDashengLM.

## A new type of question on the same bytes

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" ask qwen session.bin "What is making the loud sound?" --format word
```

This mode asks the pretrained reader for a short answer without offering options. It uses Direct by default on both models. The matching [short-answer experiment](OPEN.md) uses the same instruction and greedy decoding with a limit of eight generated tokens. The output includes the unedited text, token IDs and termination status. A model may produce more than a word or an incorrect answer.

## A smaller budget

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" reduce qwen session.bin quarter.bin --divisor 4
bash "$a/memory.sh" inspect qwen quarter.bin
bash "$a/memory.sh" ask qwen quarter.bin "Can you hear footsteps?" --rule rebind
```

Reduction keeps the quantized higher-variance coefficients for every frame. It can be performed after the original recording is gone. The output consists solely of the channel data, padding if needed, and the length footer. Records cannot be enlarged to recover the discarded components. A divisor of 1, 2, 4 or 8 means using all, half, a quarter or an eighth of the model's standard byte budget.

When a model has an eligible recommendation in [the development choices](budget_lock.json), the two commands below use it without tuning on the incoming recording. Selection uses the loss bound in [the budget protocol](RETENTION.md). The ordinary default remains the full-budget primary method.

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" write dasheng selected.bin recording.wav --divisor selected
bash "$a/memory.sh" ask dasheng selected.bin "Can you hear running water?" --rule selected
```

## Use both axes of the same file

For the [low-rank comparison](FACTOR.md), compress an existing full file without reading the original sound. Both direction matrices and all fitted amplitudes are contained in the smaller record. The CPU command accepts divisors 2, 4 and 8. The inspection and question commands recognize the format automatically.

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" reduce qwen session.bin small-factor.bin --divisor 8 --codec factor
bash "$a/memory.sh" inspect qwen small-factor.bin
bash "$a/memory.sh" ask qwen small-factor.bin "Can you hear footsteps?"
```

Use `--rule policy` or the default for the eighth-size comparisons. For MiDashengLM the specified eighth-size alternative keeps the ordinary frame format, so omit `--codec factor`. The standard `--rule selected` refers exclusively to the earlier frame decision. To change the rate or format of a factor file, start again from the full file. There is no lossless way to undo the reduction.

## Limit decoder input length independently

These commands use the fixed binary policy with the original, full-size file. The numbers 4 and 16 request least-squares temporal segmentation with proportional attention. The measured development choice applies only to records with the frame count used in that study (256 for Qwen, 51 for MiDashengLM). Selecting an unavailable length returns an error.

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" ask qwen session.bin "Can you hear footsteps?" --positions 4
bash "$a/memory.sh" ask qwen session.bin "Can you hear footsteps?" --positions 16
bash "$a/memory.sh" ask qwen session.bin "Can you hear footsteps?" --positions selected
```

The reported acoustic input count excludes text. Rebind uses this many acoustic inputs before passing the four temporary writer outputs to the reader. Tests of a shorter input do not imply it preserves the full reader's answers.

## Per-recording directions

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" write qwen compact.bin recording.wav --codec adaptive
bash "$a/memory.sh" inspect qwen compact.bin
bash "$a/memory.sh" ask qwen compact.bin "Can you hear coins dropping?"
```

The [adaptive format](ADAPTIVE.md) includes the temporal and channel directions, one width pair and amplitude per component, and a six-byte header. It starts at the same byte budget as Frame. It uses a full-length acoustic reconstruction. The reader identifies it from the file. Use `--format word` for a generated answer. The default binary reader and the `direct` and `rebind` overrides work as before. The Frame-only calibration, automatic size selection, length reductions and shared-basis collections do not apply to these files. Explicit divisors 2, 4 and 8 at write time are experimental and have no accuracy guarantee.

For Qwen the current implementation derives a matrix from the existing model once per loaded worker and keeps 20 MiB plus a 16-KiB bias in memory. The response includes `preparation_s` and `derived_bytes`. This command-line example starts a fresh worker for each command that uses a model. The [isolated example](adaptive_check.py) erases the input copy between the two model calls. The saved transform is not a waveform and may still disclose information about the audio.

## Choose the amount to read after saving

Start with a full file made by `write --codec adaptive`. These CPU operations create local records that can be read independently. Keep the arrangement order `planes` for the proposed schedule. Use `--order whole` for the whole-component comparison.

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" arrange qwen compact.bin flexible.bin
bash "$a/memory.sh" invert qwen flexible.bin recovered.bin
cmp compact.bin recovered.bin
bash "$a/memory.sh" prefix qwen flexible.bin half.bin --divisor 2
bash "$a/memory.sh" prefix qwen half.bin quarter.bin --divisor 4
bash "$a/memory.sh" inspect qwen quarter.bin
bash "$a/memory.sh" ask qwen quarter.bin "Can you hear laughter?"
```

A divisor refers to the original size. Thus `quarter.bin` has exactly the first 8,192 bytes of `flexible.bin`, and `half.bin` the first 16,384. MiDashengLM uses 7,168 and 14,336 bytes respectively. The `prefix` command reads just the requested number of bytes from the start. The client could obtain them through a byte-range request. Verify file length and compare a trusted hash before use. A partial file cannot be inverted to a full record. The shorter input still expands to the usual number of frames at query time.

The [CLI check](prefix_check.py) verifies the inverse, reduces the file, removes the full and intermediate records from the example directory, and sends only the shorter file and the current prompts to a model worker in the live test. Use [the schedule description](PROGRESSIVE.md) and the [independent numerical certificate](plane_cert.py) to interpret the bit counts. An optimal score in that calculation makes no guarantee about any particular response.

### Fetching the rest only for close decisions

Use a full `planes` file produced by `arrange`. The [fixed rule](SUFFIX.md) asks for the first half on each request. The worker fetches the suffix only if the two option logits differ by less than 3.125 on Qwen or 1.375 on MiDashengLM. It then answers again with the same question, layout and model, using the complete bytes. Each question begins with its own stream.

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" selective qwen flexible.bin "Can you hear rain?" "Can you hear a car?"
```

The JSON reports `first`, `result`, `request_suffix`, `bytes_read` and the SHA-256 digest of the bytes actually fetched. A stopped read cannot validate the unseen suffix. Validate untrusted input before making it available to this service. Filesystem or transport buffering can differ from application bytes. The reader keeps its model resident across questions. Each continuation pays for an additional evaluation. The [end-to-end check](suffix_check.py) exercises both paths on one older recording per model.

### Retaining bytes across questions

A client can keep bytes even if it never saves a conversation. The following command uses one loaded model, one open record and independently constructed prompts. It never reopens the recording. Start with a complete planes-ordered file such as `flexible.bin` from above.

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" selective qwen flexible.bin \
    "Can you hear rain?" "Can you hear a car?" --cache fixed
bash "$a/memory.sh" selective qwen flexible.bin \
    "Can you hear wind?" "Can you hear laughter?" \
    --cache switch --word "What sound is loudest?"
```

- `--cache fixed` scores the first half for every prompt. It uses the complete record only for small gaps, following the original rule even if the suffix has already arrived. Under deterministic scoring, every binary reply matches the independent selective command and is invariant to order. This is the preferred mode if repeatability matters.
- `--cache switch` switches permanently to complete reads after the first fetch. Later requests cost one evaluation each, with no further transfer. A question may get a different answer if issued in another order. The [four-question replay](SESSIONS.md) measures that tradeoff.
- `--word` optionally appends one Direct short generation prompt. It always needs the full file. The result separates `binary_bytes` from the total `bytes_read`. Omitting `--cache` retains the original fresh-stream behavior.
- In each row, `bytes_read` counts newly fetched bytes, `bytes_cached` is the running total, and `bytes_used` and `sha256_used` describe the representation used for this answer. In switch mode a null `first` means that the reader already had the whole file and skipped the prefix evaluation. A full read after a close decision uses two binary evaluations. One short generation counts as a single request even if it emits multiple tokens.

The [one-way stream tests](test_byte_session.py) exercise both file sizes, stopped reads, tied logits, premature EOF and exact threshold cases. The [command checks](session_check.py) use old development records. These examples test the interface only. They do not enter the estimates.

## A file for multiple recordings

Use one record size and one model. The example assumes `first.wav` and `second.wav` are available and that the output names are unused.

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" write qwen one.bin first.wav
bash "$a/memory.sh" write qwen two.bin second.wav
bash "$a/memory.sh" reduce qwen one.bin one.small --divisor 4 --codec factor
bash "$a/memory.sh" reduce qwen two.bin two.small --divisor 4 --codec factor
bash "$a/memory.sh" collect qwen pair.amset one.small two.small
bash "$a/memory.sh" catalog qwen pair.amset
bash "$a/memory.sh" query qwen pair.amset 1 "Can you hear rain?"
```

`collect` writes a table prefix and the records in the order supplied, verifies them and returns the SHA-256 receipt. `catalog` checks the header, length and every record's layout on CPU. Compare its SHA-256 with the original receipt to detect a change to a valid code. `query` uses the zero-based index, reads the shared transform and one row, then runs the same inference path as `ask`. No individual record file or local PCA tensor is needed to answer. Keep the model files, the format metadata and the selected writer. Passing `--format word` works for short answers. The [end-to-end check](collection_check.py) removes all four input rows before querying the third recording.

Amortize the transform over enough recordings. Two rows make a convenient usage example and a poor compression ratio. At 10.25 seconds, Qwen's quarter-size Factor breaks even against four BF16 vectors at 172 rows. MiDashengLM's eighth-size Frame breaks even at 81. The ratio changes with the longest required basis prefix. The [collection experiment](COLLECTION.md) includes this cost in a comparison with an equally large container of compact Opus streams.

## Limits

Ordinary frame files carry a length footer. The factor format uses a two-byte format tag followed by the same length field at the front of the file. The caller supplies a model identity and the directory supplies the exact weights, transform and code version. Inspection validates length, byte count, codes and padding. It returns a SHA-256 digest to compare with the write receipt. It cannot authenticate a new file or identify every damaged coefficient. Keep the digest separately if integrity matters. A representation of a recording may still leak information about its contents.

Individual records exclude the shared frozen model and the frame basis. Collection files include the required prefix of the basis. Restoring all projected frames costs model positions even at a low rate. The tests concern binary next-token decisions and short answers. They do not validate transcription, long-form generation, speaker identity or interactive conversation.

## A cutoff for one new question

The experimental [reference rule](BACKGROUND.md) uses Qwen Rebind on full-size Frame or adaptive files. It failed its development gate and is included as a diagnostic only. Create one file for each of 31 distinct background recordings using `write`. Keep unrelated target recordings outside that directory. Use comparable recording conditions and the same codec throughout. A threshold calibrated on one background distribution may behave differently on another. The background examples carry no calibration labels.

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" rank-fit qwen question.json "Can you hear a piano?" backgrounds/*.bin
bash "$a/memory.sh" rank-ask qwen question.json first.bin second.bin
```

The first command scores all 31 backgrounds and stores their 24th smallest margin, the question text and configuration checks in the profile. Use `--seed` or `--yes-last` on that command to change those settings. The second command requires only the question profile and the target files. A tie at the cutoff gives no. The JSON also exposes raw logits, the native yes margin, and the amount above or below the cutoff. Changing the question, writer, layout or codec requires a new profile. The 992 KiB background collection can serve many profiles. Each profile itself consumes bytes reported by the program. Local timings cover the worker's read loop with weights and text embeddings resident. The process launch, weight loading and validation by the frontend are additional costs.

### One target with no saved profile

```sh
a=final_event_k4/reuse
bash "$a/memory.sh" rank-once qwen first.bin "Can you hear a piano?" backgrounds/*.bin
```

The command validates the complete list of records and checks that the target differs from every reference by SHA-256. It scores the target first, then runs the reader on references in argument order. As soon as 24 scores are strictly below the target, the answer is yes. Once eight are greater or equal, it is no. The output includes the number of model calls saved, both counts and the range of possible upper-tail fractions given the unread scores. It cannot be reused as the cutoff for another file. All 31 files still need to be present and readable for validation. The saving concerns calls to the reader. A profile is more useful when the question recurs. See [the cost calculation](RANK_COST.md) for the exact stopping argument.

## Checking the archived examples

The [Qwen trial](qwen/example.json) and [MiDashengLM trial](dasheng/example.json) show how the same record is used after deleting the source copy. Run `demo_check.py` without arguments under the CPU settings in the [replay guide](https://github.com/JianBin0218/mai-final/blob/1fc8c796fedbadca089951f61eb511815012f3fd/final_event_k4/paper/reuse/REPLAY.md). It checks the logged hashes, sizes, option order, binary margins and the format of the generated reply. With model weights and the original development recording, `--live` runs any missing example through the same public commands. It leaves existing examples intact. These operations test the interface. The human evaluations use distinct recordings.
