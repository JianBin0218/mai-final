# Does simulation error affect the primary decision?

This optional check revisits the 80 familiar-name source quartets. The paper used 20,000 whole-group draws and an additional analysis crossing the same groups with six writer fits. We kept those results intact. Here we compute the two percentile intervals over the **entire empirical resampling distribution**. Both readers meet all three requirements under both calculations. This removes Monte Carlo variation conditional on the observed sample. It does not remove sampling uncertainty, guarantee coverage or test an additional set of recordings.

## Reproduce on a laptop

Extract the whole poster kit and open START.html. Below the main numbers, open the panel about Monte Carlo error to compare the lower endpoints. Toggle writer resampling there. The same panel is available in the Chinese version.

With Python 3.10 or later, the following commands run offline in the extracted folder. The first usually takes a few seconds. The second can take several minutes. Each uses a single process, with no model, waveforms or third-party packages.

~~~sh
python3 -I -S exact.py
python3 -I -S exact.py --crossed --json > reproduced.json
python3 -I -S -c "import json; assert json.load(open('reproduced.json')) == json.load(open('exact.json'))"
~~~

Run one command at a time. On the project workstation, prefix each command with `taskset -c 0-3`. The script also works in the Git checkout, where it reads the browser file from the parent directory. It computes from individual binary decisions embedded in explorer.html. It never reads exact.json. The kit builder checks the decisions against 250,880 pairs of original logits and checks the question order, source substitutions and packet digests. Repeated reads of a deterministic answer count only once in this logit check.

## What is being estimated?

The four files in a group contain AC, AD, BC and BD, in that order. A question about C compares AC to AD or BC to BD. The questions asked before storage can then concern A or B. We repeat this construction for every target. One pair succeeds if the positive recording receives yes and the negative recording receives no, with the same option layout in both calls.

The frozen choice is Rebind on Qwen2-Audio and Direct on MiDashengLM. We compare it with the original Matched writer. Each criterion uses the lower endpoint of a two-sided 95% interval.

| Output | Unit | Requirement |
|---|---|---|
| transfer | Change in paired success after a question change, percentage points | Above zero |
| retention | Change in paired success on original questions, percentage points | At least −5 |
| single | Single-answer accuracy on the new questions, percent | Above 50 |
| timing | Paired change from Early to Rebind on the same record, percentage points | Separate contrast |

The timing comparison holds the writer, file and pass count fixed. It refers to when the question reaches the writer. It does not measure elapsed time. The JSON reports integer totals and units for the means. Its ratios encode percentile endpoints as fractions. Repeats over layouts, targets and fits contribute to a quartet's measurement. Every resample keeps that quartet intact.

## Counting the distribution

At a fixed choice of six fits, each of the 80 groups contributes an integer count or a signed difference. Subtract the smallest value and divide by the greatest common divisor of the differences. This shortens the polynomial. If the adjusted scores are $x_i$, set

$$P(z)=\sum_{i=1}^n z^{x_i}, \qquad Q(z)=P(z)^n,\qquad n=80.$$

Each coefficient of $Q$ counts ordered draws having one sum. From $P Q'=n P' Q$, for $j>0$,

$$Q_j=\frac{\sum_{k=1}^j ((n+1)k-j)P_k Q_{j-k}}{jP_0},\qquad Q_0=P_0^n.$$

The code checks integer divisibility, total mass and mean, then restores the original scale. For groups alone the total mass is $80^{80}$. For crossed resampling, a **single** multiset of six fits is shared by all groups in a draw. There are 462 such multisets. Give a multiset with multiplicities $c_i$ weight $6!/\prod_i c_i!$. Accumulate the histograms before computing the percentiles. The total mass is now $80^{80}6^6$. Repeating a seed-independent Direct decision across fits leaves its rate unchanged.

For mass $N$, the two endpoints interpolate between adjacent zero-based ranks at $(N-1)/40$ and $39(N-1)/40$. We use integer counts and rational interpolation, converting to decimals only for display. Small exhaustive examples check both resampling schemes, including ties, constant values and negative changes.
