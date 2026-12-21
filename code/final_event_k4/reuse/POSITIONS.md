# A cap on the audio positions processed at retrieval

A secondary extension fixed during encoding, before inspecting any new test decisions. The storage rule and the primary Direct or Rebind choice for each model stay fixed. We test how many positions must be sent to the decoder on a full-size record. This is a separate intervention from reducing the number of bytes. The main method and its success criteria are unchanged.

## From the same bytes to a shorter read

At read time, unpack the T by k signed projection coefficients on the existing 4-bit record. Do not construct the T by D frame embeddings. Split time into n contiguous nonempty segments. Average the decoded coefficients in each segment and apply the shared inverse projection to just n means. The affine reconstruction commutes with averaging. All decisions about time are computed from the record without a question. No segment boundaries are saved separately.

Use equal duration segments with boundaries floor(jT/n), or choose the exact least squares piecewise constant approximation in the retained coefficient space. For the latter, compute all within-segment sums of squared distances to the segment mean from a prefix sum of coefficient vectors. Dynamic programming minimizes their total over partitions. For the ordinary decoder, compress positional indices along with the inputs, exactly as for shorter input audio. For the duration-aware decoder, assign each mean the earlier midpoint position and preserve the original suffix positions. Each acoustic key gets an additive log segment-length attention bias, in the spirit of [proportional attention](https://arxiv.org/abs/2210.09461). Use the number of frames up to the midpoint for a segment attending to itself in causal order. Retain causal masking. The two variants differ in positions and weights, not trained parameters. No exact preservation of behavior is assumed.

Read Direct with n acoustic inputs in the frozen decoder. Read Rebind with n acoustic inputs in the frozen writer and four of its ordinary BF16 outputs in the frozen reader. The full sequence of hidden-width acoustic embeddings and any previous question are unavailable. The n-position limit concerns acoustic inputs in each model pass, excluding text. We count compression, segmentation, writer, reader and context costs separately. A reduction in positions need not speed up a device.

## Development choice

For each backbone use the 32 development quartets, six Matched writers when applicable, and both option layouts. Compare n = 4, 8, 16, 32 and higher powers of two below the original frame count. Include n = floor(3T/4) as another candidate, and the unshortened code from the development rates run. For each shorter length try both partitions and both position conventions.

Use the paired original-question loss bound U in [RETENTION.md](RETENTION.md) with the full uncompressed Matched diagonal as reference. Hide the truth orientation before calling the selector. Keep candidates with U at most five percentage points. Choose the fewest acoustic inputs. At equal length prefer uniform partition over optimization, then the ordinary decoder over modified positions. Abstain if none qualifies. All metadata, the code and this rule are pinned before opening current outcomes. We will compute the actual recommendation only after its independent development run. Results on the new groups play no part in it.

## Test

On every one of the 80 fresh sequential groups with familiar event names, test the chosen candidate if eligible, and always report the optimized partition with duration correction at exactly 4 and 16 acoustic positions. The latter two are fixed stress tests and cannot replace a failed recommendation. Show paired changes relative to Matched, the unshortened record and the earlier baseline of four pooled frames. Use the original three inequalities against Matched and the same group and crossed bootstrap. Report which checks pass in each model, including failures to preserve old questions. Claim success under a strict four-position limit only when the **same fixed four-position test** passes the original criteria for both models. Separately, the original full-size storage result remains interpretable even if all shortened reads fail.

The other four-position screens in [SHORT_READS.md](SHORT_READS.md) operate on old material only. Their query probes, per-layer caches and per-example input optimization are different mechanisms.

## Cost measurements

Time the released policies in a separate pass on the 128 development mixtures, for an individual query using one layout and the seed-17 writer as applicable. Compare the full code, the recommendation if any, and both fixed stress tests. Run four warmup cases, vary request order by deterministic shuffle, warm text-only embeddings, synchronize the device, start with the bytes in host memory, and include every step through computing the final two logits. Use a combined full-sequence writer forward for the one-query case with or without a reduced prefix. This checks the retrieval cost of shortening the acoustic input, separately from the original runtime test. These measurements do not enter selection.
