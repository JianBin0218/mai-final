# Waveform control at reduced capacity

This is a secondary comparison designed during initial encoding and before viewing fresh answers. The main Opus competitor in COMPARISONS.md remains unchanged. At reduced capacity the standard Ogg interface may fail to return a recording within the byte limit. For this reason we provide a second, compact implementation at *all four* budgets. It is independent of the original question, the current question and any reference answers.

## Allow the competitor the full budget

Use libopus 1.6.1 ([release and source hash](https://opus-codec.org/downloads/), [encoder API](https://opus-codec.org/docs/opus_api-1.5/group__opus__encoder.html)) at complexity 10, mono audio mode, 16 kHz and fixed-size 60 ms frames. The same preprocessing as for the Ogg control converts the source to 16 kHz. Store the number of samples and encoder lookahead in six little-endian bytes (unsigned four and two bytes). Append enough zero samples to cover the delay and complete the final packet. Share the remaining bytes uniformly across the packets. If there is an integer remainder, the packet ending at position i has cumulative size floor(i times payload bytes divided by the number of packets). Thus adjacent sizes differ by at most one byte.

Set the fixed rate for each packet to match this size, and verify every packet. The decoder infers all packet boundaries from these six bytes and the file size. It decodes all packets in order, removes the encoder delay and trims the final padding. All models use exactly the original number of 16 kHz samples. There is no container penalty or uncounted side stream. This simple private layout needs a decoder that understands the format. It is a sequence of Opus packets, not an Ogg file.

## Comparisons

Use all 80 familiar sequential groups. Each 10.25-second recording gets exactly the same capacity as the four-bit frame method at divisors 1, 2, 4 and 8 of the full size in bytes. Evaluate original and new paired accuracy for both Direct and Rebind, with the existing weights, all original layouts and all six seeds. Use the same read rule on both methods in each comparison. Retain every result, including a stronger replay result. For orientation also report each method against full audio. Use the original paired bootstrap and crossed sensitivity.

Highlight the difference in new paired accuracy **at one eighth of the original budget** using the primary development read rule of each model. Claim an advantage at this operating point only if each model's paired lower endpoint exceeds zero. A claim of practical retention at this budget also requires the original primary criteria versus Matched in each model. No action alters the full-size primary test or the separate bound-based selection. This comparison measures one specific waveform encoder configuration. It cannot rank all codecs, and a waveform can be replayed for tasks outside this study.
