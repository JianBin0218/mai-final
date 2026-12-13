# Reading a second event from a single frozen memory

For each recording, the question-only writer receives the first event question and produces four vectors. The native reader sees these vectors with the second event question. The supervised reader receives the same vectors and the identity of the requested event, which selects its trained ridge classifier. This is a closed-vocabulary event-presence test. Presence and absence are balanced within each scored group and requested event.

The MiDashengLM fits reuse the original Qwen training function, its 49 target stems and its fixed regularization. Each fit uses only the 192 ESC training recordings, with no development or test calibration. The pooled baseline fits the same per-event ridge function to four temporal averages of the frozen backbone’s projected audio on those training examples. Each model uses its own projection. Native-reader accuracy averages the two answer layouts. Every other reader makes one decision per recording and follow-up. The previous Qwen per-trial predictions supply the comparison. [Protocol](protocol.txt)

## Results

Each cell gives native / latent ridge / pooled ridge accuracy (%) on the same eligible follow-up questions. Eligible counts are per seed. The two urban conditions reuse the same sources.

| Test | Eligible / total | Qwen2-Audio | MiDashengLM | MiDashengLM latent minus native, pp (95% interval) |
|---|---:|---:|---:|---:|
| ESC | 252/256 | 50.7 / 84.0 / 81.0 | 50.1 / 65.1 / 84.9 | +15.0 (+10.3 to +19.7) |
| DESED | 56/256 | 47.6 / 74.4 / 64.3 | 45.5 / 63.7 / 87.5 | +18.2 (+11.9 to +24.4) |
| Urban0 | 160/320 | 44.3 / 66.0 / 76.2 | 49.6 / 53.8 / 67.5 | +4.2 (+0.1 to +8.2) |
| Urban6 | 160/320 | 46.5 / 66.0 / 73.1 | 49.2 / 52.5 / 68.1 | +3.3 (-0.6 to +7.1) |
| DogEngine | 224/224 | 45.6 / 72.6 / 74.6 | 53.6 / 56.8 / 67.4 | +3.3 (-0.9 to +7.1) |

On ESC the MiDashengLM latent ridge scored 60.7%, 60.7% and 73.8% at seeds 17, 23 and 41. The 95% paired interval for MiDashengLM minus Qwen latent ridge was −24.5 to −13.2 pp on ESC. The MiDashengLM pooled ridge outperformed its latent ridge in all five conditions. Their paired differences ranged from 10.6 to 23.8 pp in favor of pooling, with every interval above zero. DESED includes only 56 questions on three event labels. The unequal-level urban and dog/engine intervals for the latent-minus-native gain include zero. These comparisons describe information accessible with the fixed, supervised readout.

All 4,128 MiDashengLM test tensors across the three seeds matched the hashes from native scoring, including the follow-ups outside the probe vocabulary. The comparison uses 852 of 1,376 possible clip/target questions per seed. [Every model and seed](comparison.csv) · [Group intervals, coverage, event-level accuracy, sensitivity and specificity](summary.json)

## Reproduction

Run from the repository root. The CPU analysis verifies checkpoint provenance, the archived native answers and identical target coverage. The percentile intervals use 10,000 paired source-quartet draws and fixed seeds. Urban draws are stratified by source fold, and the two urban levels share recordings.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python final_event_k4/third_model/readout/analyze.py

To refit and rescore, restore the study waveforms and the pinned MiDashengLM setup, then run the three jobs sequentially on an idle physical GPU. Each job checks all 880 waveform hashes and compares both memories per test clip to the hashes saved when the native reader answered on that waveform.

    set -e
    for seed in 17 23 41; do
      final_event_k4/third_model/launch.sh "$GPU_ID" "$seed" readout
    done

Each seed directory contains a decoder bank, a per-trial prediction file and an audit with the frozen writer checksum. For a single follow-up, select its stem in the bank's labels, flatten the four-vector writer output and apply that row's ridge weights and bias. A score strictly above zero predicts presence. [Model and waveform setup](../README.md)
