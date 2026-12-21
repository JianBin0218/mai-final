# Development experiments on the number of decoder positions

The primary archive controls persistent storage and lets the working sequence expand. We are also investigating whether we can reduce the read sequence to four acoustic positions. These screens use old development outputs for selection. There is no tuning on the outcomes of the primary test. All four-position alternatives use the same frozen models.

## Four positions in each attention layer

The first screen divides post-rotation acoustic keys and values into four chronological cells in each decoder layer. It compares mean keys and values, offsets to preserve each cell's attention mass, a fit to attention values alone, and a fit to both mass and values. A version also keeps first and last positions individually. In the fitted versions the writer processes three fixed probes asking about a generic sound. No test question enters the fit. We use post-rotation queries from the full prefix to fit the corrections by head. The objective follows [Zweiger et al.](https://arxiv.org/abs/2602.16284). Probe fitting and all memory construction occur at ingestion. Direct receives the compressed keys and values in one pass. Rebind uses those four KV positions in the writer, then the four ephemeral input vectors in the reader.

The initial screen uses earlier FSD groups 1 through 12, the writer trained with seed 17, and both option orders. It also includes lengths 8 and 16 as diagnostics and a full cache with no compression as a numerical check. We report native decisions and leave-one-quartet-out median offsets. The same generic probe bank and transient fit are shared across all reader variants.

The four-position screen is not an equal-byte result. A BF16 representation of all four keys and values costs 2 MiB on the 32-layer Qwen model and 224 KiB on the 28-layer grouped-key MiDashengLM. A subsequent equal-byte check can use separate key and value transforms per layer, learnt on the original 192 training recordings, with a length footer replacing the trailing coefficients. These shared weights and four key/value states at each layer are a different interface from four BF16 input vectors. See also [transform coding of KV caches](https://arxiv.org/abs/2608.14191).

## Four actual input vectors

An independent screen optimizes only four BF16 inputs per recording, with the frozen model itself supplying the objective. A teacher reads the full feature sequence with three generic prompts, none of the event questions. A student reads four inputs in the same position in the native prompt. Match the suffix hidden states at seven depths. We initialize at temporal means and perform 40 Adam updates on each record alone. We score the initial tensor and the tensors at 8, 20, and 40 updates. There are no updates to the decoder. This is an expensive ingestion procedure with no added record metadata. We use the same earlier 12 groups and reader evaluation, so any improvement is exploratory.

These are attempts to lower the extra read work of the equal-byte solution. A failure of either optimizer would leave open other four-position constructions. No uncompressed KV result or probe fit can establish the full-byte result by itself.
