# Checking the gap between 25% and 50% cross-slot training

**Secondary development analysis, 21 December 2026 in Taipei.** The [original seven recipes](mix_protocol.md), [penalty](mix_frontier.md), tests and decisions are unchanged. The reader-specific primary selection remains restricted to those seven points. This addition was motivated by the first five Qwen development scores, seen while the original pilot was running. No new test item has been scored.

On the 32 development quartets at seed 17, Qwen goes from M = 74.22%, P = 7.71% at 25% cross-slot training to M = 61.33%, P = 59.57% at 50%. The signed score 100S goes from 67.38 to 0.59. The first clears the development retention threshold of 73.13%, the second misses it. A lottery over the original recipes need not behave like training a writer at an intermediate fraction.

## One targeted refinement

For both readers evaluate all three remaining sixteenths between those endpoints, 5/16, 6/16 and 7/16. Use the same seed-17 pilot, supervision and development set. In each of the seven training versions, take prefixes of 15, 18 and 21 complete quartets from the same permutation. Reuse the exact cross-slot bijection from the all-cross recipe on each selected quartet. The assignment code must agree with all seven original schedules at every shared point. Keep the same initial tensors, order, question layouts, 10,752 read exposures, 448 updates, objective and optimizer. No adaptive stopping.

Apply the original development rule to the union of ten points. Maximize paired follow-up accuracy P subject to original paired accuracy M at least M₀ − 5 points. Break ties by higher M and then lower fraction. Report all six extra pilot scores. There is no new compromise search or penalty. If an extra fraction wins for a reader, train just that extra fraction with the five remaining seeds for that reader. Otherwise reuse the previously selected fits. Freeze the expanded choices and every required fit before scoring the 48 test quartets.

Use the same 48 quartets, five nonpilot fits, reader and inference protocol. Compare the expanded choice with Matched+ and Fixed under the original quartet-only and crossed resampling schemes. Reuse the stored contrasts when the original winner is unchanged. This is a selection-sensitivity analysis. It does not change the confirmatory comparison, add new test groups, support interpolation to all continuous fractions or extend the seven-recipe bound. No natural data are used to refine this choice.
