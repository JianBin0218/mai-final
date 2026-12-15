# When to open the reserved recordings

This implements the contingency in [the reference plan](BACKGROUND.md). It is written before either the 16-group encoder screen or the 64-group reference screen has produced a result. The reservation, earlier outcomes available at design time, intervention definitions and pass thresholds remain as in the [source reservation](RESERVE.md), [encoder protocol](FOLLOWUP.md) and [reference protocol](BACKGROUND_TEST.md).

Each encoder must earn its place independently. Let A mean at least one encoder meets its own gate and R mean the Qwen Frame reference rule meets its gate. The [decision record](followup_design.py) stores the three actual booleans by model and rule as well as the digests of the two source decisions.

| A | R | Permitted reserved comparisons |
|---|---|---|
| No | No | Keep the reserved set unused. |
| Yes | No | Run the encoder comparison with each passing encoder and the original Frame policy elsewhere. Omit all reference reads for new questions. |
| No | Yes | Activate the separate reference study only. Use the original Frame and equal-size waveform files with Matched and complete-feature controls. No adaptive files, uniform files or adaptation claim. |
| Yes | Yes | Lock both studies before scoring anything. Reuse each common target prediction and apply the reference rule separately. |

The two models share an implementation of the Matched, Frame and Opus measurements. In a reference-only run, MiDashengLM supplies an unadjusted replication of these controls. The reference intervention remains Qwen only. The targets are the 128 repeated-name groups and the 64 new-name groups in full, and the two reports stay separate. A passing result on one group of names cannot rescue the other.

Build the decision record only after both earlier screens finish. Freeze the eligible protocols simultaneously before the first model call on a reserved target or new reference question. Every subsequent read verifies that decision. Replay of a frozen test never chooses from a new GPU's development results. The full CPU release instead checks that the published development scores imply the archived decisions.
