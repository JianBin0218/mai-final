# How much can the mixture of questions matter?

A sensitivity analysis after the [two additional source cohorts](FOLLOWUP.md). We fix each of the originally evaluated systems, every recording and the empirical performance conditional on each target name. No fitting or inference is done here. A rare name can have very few independent groups. All conclusions concern observed means. The original decisions based on paired intervals are unchanged.

## What moves

For a target name $i$ with $n_i$ source groups, the original question weight is $p_i=n_i/\sum_j n_j$. There are four distinct targets per source quartet. We change the weights over targets, keeping the conditional distributions of sound substitutions, initial questions, fits and layouts fixed. Thus for example a request about a piano is still drawn from the very same trials about pianos. This is different from changing the rate at which a piano is actually present.

For each method we ask three questions. Let $z_i$ be the signed slack of an observed rate in percentage points.

| Criterion | Slack for target $i$ | Accept |
|---|---|---|
| Original paired accuracy | Current minus old original plus five | $\ge 0$ |
| New paired accuracy | Current minus old redirected | $>0$ |
| New single accuracy | Current minus fifty | $>0$ |

Under question weights $q_i$, the observed slack is $s(q)=\sum_i q_i z_i$. Every point criterion holds for every mixture if and only if it holds at every individual name. A single failing target is a counterexample.

## Smallest shift that can invalidate the point criterion

Total variation is the minimum mass moved between names, $\frac12\sum_i|p_i-q_i|$. For a budget $r$, take any name minimizing $z_i$. Transfer mass to that name from the largest slacks first. Stop at $r$ or when no difference in slack remains. A unit transferred from $i$ to $j$ reduces the weighted slack by $z_i-z_j$. Replacing a destination by a minimum cannot reduce that decrease. A minimum destination has capacity for the mass of every nonminimum donor together. Exchanging a unit from a lower donor for one from a higher available donor cannot reduce the decrease either. This proves the greedy solution.

At the boundary stop when the reduction reaches $s(p)$, taking a fraction of the last donor if necessary. If the worst target passes, failure is impossible. If the empirical distribution already fails, distance is zero. At a weak boundary of zero with a negative worst target, the infimum is also zero. For original retention, hitting equality still passes. Any further move towards a strictly worse target fails. For the two strict inequalities, equality itself fails. The nearest failure of the conjunction is the smallest of the three infima. The worst distributions for different inequalities need not coincide.

## Reproduction and examples

The [recount](name_shift.py) computes integer statistics from the raw A/B logits. One name in one quartet has two pairs, six fits and two option layouts. The two possible initial prompts give 48 redirected trials. Original and current pairs use 24 trials weighted twice. The single measure uses the 48 component responses. Deterministic Direct decisions are repeated for comparison to each fit. The count of independent groups does not increase. The code verifies named, equally weighted and ordinary estimates against the original scorer and computes distances with rational arithmetic. [Tests](test_name_shift.py) enumerate all redistributions on small probability grids for which the exact boundary lies on the grid.

[Results](name_shift.json) give counts, individual minima and distances for the three full-size readers on both cohorts. For Adaptive on Qwen with repeated names and on MiDashengLM with new names, every weighting passes the three point criteria. On Qwen with new names, the first boundary is for the new paired gain at 3721/6200 of the mass moved. On MiDashengLM with repeated names, the first is for original retention at 81209/152384. Try [Qwen with new names](https://github.com/JianBin0218/mai-final/blob/1fc8c796fedbadca089951f61eb511815012f3fd/final_event_k4/paper/reuse/explorer.html#tab=recover&m=qwen&pool=1&codec=0&axis=1&mix=70&lang=en) or [MiDashengLM with repeated names](https://github.com/JianBin0218/mai-final/blob/1fc8c796fedbadca089951f61eb511815012f3fd/final_event_k4/paper/reuse/explorer.html#tab=recover&m=dasheng&pool=0&codec=0&axis=0&mix=60&lang=en). The slider recomputes the worst empirical average. The case button favors a loss when displaying an example. It has no role in computing the mean.
