# Holding acoustic storage fixed while varying reader length

A second FSD50K cohort contains 192 new recordings from 192 uploaders. All recording IDs and uploaders are disjoint from the first 192-clip FSD study. The same source-label and duration rules supplied 12 development and 36 test quartets. Both full-audio models passed the development gate; both had 78.1% follow-up accuracy versus 50.0% from text alone. The manifest and endpoints were committed before scoring. Each compressed reader input was derived exclusively from its stored tensor. The 64-position inputs always used the same length regardless of clip duration.

| Fresh test, unseen question accuracy | Qwen2-Audio | MiDashengLM |
| --- | ---: | ---: |
| Full audio | 73.6% | 88.2% |
| Four temporal means, four reader positions | 49.3% | 79.2% |
| Same means, sixteen contiguous copies each | 50.3% | 81.9% |
| Same means, four-vector sequence tiled sixteen times | 50.0% | 81.9% |
| Global mean of the four means, repeated 64 times | 50.3% | 75.3% |
| Original question-aware writer, four positions | 48.7% | 50.0% |
| Same writer, sixteen contiguous copies per vector | 49.5% | 50.5% |

The paired 95% quartet interval for the contiguous expansion gain was +1.0 percentage point [0.0, +2.8] for Qwen and +2.8 [−0.7, +5.9] for MiDashengLM. Neither met the preset primary criterion. MiDashengLM benefited from using four distinct means over one global mean at the same 64 positions (+6.6 [+3.8, +9.4]); contiguous blocks and interleaved tiling performed alike on these identity questions. Resolution, embedding distributions and learned readout remain potential explanations for Qwen's low pooling accuracy. These results concern fixed repetition and cannot rule out other reconstructions.

MiDashengLM's 64-position pool gained 31.9 points [+25.5, +38.7] over its original writer on unseen follow-ups; matched accuracy changed by −5.1 [−10.3, 0.0], missing the five-point noninferiority criterion. Qwen's matched accuracy declined from 84.5% to 50.0% when substituting the same acoustic approach. Length expansion costs reader compute; token count is measured, latency is not.

Run prepare_fresh.py with the project Python from the repository root to reconstruct the label-based selection and verify pinned waveforms. Run final_event_k4/read_length/run.sh with one idle GPU for both dev gates and the six eligible writer evaluations, or use report_length.py on CPU to audit scores and reproduce paired intervals. Both question types and both answer layouts consume the same tensor within each arm. The full, pooled and mean-only controls are deterministic and scored once per model. Conditions sharing stored acoustics are verified by SHA-256.
