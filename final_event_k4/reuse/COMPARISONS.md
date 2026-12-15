# Additional comparisons specified before opening the test results

All items on this page are secondary. They do not change the choice of a read rule or any primary test. Use all 80 groups in the primary sequential condition, the two fixed read rules and the same resampling scheme. Keep the full 8D-byte results regardless of these comparisons. The tested clips were originally sampled at 44.1 kHz. A representation captures only part of the byte/compute trade-off.

## Alternative use of the same bytes

Store a complete Ogg Opus stream including container overhead for each recording, under the same model-specific cap (8D bytes). Use the repository's existing fit_stream on its standard 16 kHz mono preprocessing with no reference to any question. Select the lowest compression parameter that fits in the deterministic seven-step search, with the existing 8 kHz fallback. Retain the size including headers and the SHA of decoded samples. The container carries enough information to recover its own length. Use the decoded full recording and incur feature extraction again for each query. Report Direct, Rebind and the already selected read rule. The contrast is paired recording accuracy at the same byte cap. This is an important competing option where storage of replayable audio is allowed. Also report the uncompressed equivalent of each read rule. No claim of privacy follows from caching model features.

## Rate

Keep every frame. Apply the same training basis, scaling, signed four-bit quantizer, two length bytes and read rules at one half, one quarter and one eighth of the nominal byte budget. Replace 8D in the rank calculation by the new byte allowance. Also run both read rules with the old four averaged projected positions. These comparisons address storage and temporal compression individually. Do not select a new rate or switch a read rule using these results.

## Runtime

Measure a single request, one option order, on the previously used development mixtures. Compare first recording ingestion, a repeated or changed question using the old four positions, a question with a cached feature record, and a request with Opus replay. Time synchronized calls on one GPU after model initialization and warmup. Include dequantization or Opus decoding, feature extraction when needed, and every invoked writer and reader. Specify input residency and whether prompt embeddings are cached. Give median and 95th percentile, stage lengths and shared parameter costs. Include the initial ingestion cost in amortized comparisons. Record model, software, GPU, number and order of observations. No latency advantage is required for the primary scientific result.

Where a short recording changes acoustic length, preserve its duration. The 144 unmodified DESED files are 136 of ten seconds, three each of seven and nine seconds, and two of five seconds. No recordings were removed in the audit of distinct decoded audio.
