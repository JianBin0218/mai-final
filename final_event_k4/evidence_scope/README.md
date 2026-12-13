# Natural dialogue evaluation

The primary outcome is whether a complete answer agrees with the original human observer. Separate annotations identify the referred-to turn and whether earlier dialogue actually supports reuse. All new annotations and answer reviews in these panels have model authorship. The released AVSD utterances and ICSI conversations have human authorship. The STARSS23 experimental dialogue frames have independent model authorship.

| Evidence | Sampling unit and comparison | Audit trail |
|---|---|---|
| AVSD intake | 432 original target turns, one per project-held-out recording. Only the 144-turn probability sample estimates incidence. | [Study protocol](PROTOCOL.md), [complete transcript audit](complete_audit.json), [human reference audit](complete_source_audit.json), [policy outcomes](paper_outcomes.json) |
| Fixed read budget | 186 acoustic turns. Native reader with aligned audio and with text alone, recording-level paired grades, and exact random allocation conditional on stratum and question form. | [Allocation protocol](waveform_control/READ_BUDGET.md), [per-recording scores](waveform_control/report.json), [random allocation](waveform_control/budget_full.json), [paired changes and timing](waveform_control/paired_budget.json) |
| Decoder transfer | 80 source-disjoint recordings from the existing answer-support confirmation. The decision is held constant. Fifteen intact cases use cached evidence. Eight cited-turn masks and eight matched control masks are reported separately. | [Frozen protocol](reuse_reader/PROTOCOL.md), [Phi results](reuse_reader/results.json), [condition-masked review](reuse_reader/affected_review_results.json), [gate and reader costs](reuse_reader/cost.json) |
| Human multi-topic follow-ups | 21 eligible recordings from 96 screened. All histories discuss at least three sounds. Four positively report at least three. Direct replay, frozen first-answer route, per-topic cache, evidence check, and checked quotations share the original words and audio. | [Selection and exclusions](human_multitopic/eligibility.json), [source and PCM separation](human_multitopic/holdout.json), [per-recording actions, referents, encodes, grades, times](human_multitopic/results.json), [second review](human_multitopic/secondary_results.json) |
| Ambiguous scope | 24 independently selected AVSD follow-ups. The transcript audit identifies a comparison with two viable exclusion sets. | [Original interpretations](local_reference/targeted/prospective.json), [checked reuse results](local_reference/targeted/certificate_target_results.json), [equivalent-request control](local_reference/targeted/certificate_transfer_results.json) |
| Acquisition of a human response | 26 original ICSI repair requests in 16 meetings. Compare a prior turn, the interlocutor's actual response and displaced speech. The frozen route chooses between the first two. | [Measured PCM outcomes](spoken_reference/pcm_summary.json), [equal acquisition budget](spoken_reference/pcm_budget_control.json), [automatic transcription and PCM by repair class](turn_transcript/backbones.json) |
| Stored acoustic measurements | 72 additional recordings. A three-byte acoustic header can answer a narrow presence question; otherwise the model reads the recording. Includes a permuted header and same-hit constant answer controls. | [Frozen method](acoustic_memory/PROTOCOL.md), [hit-level controls](acoustic_memory/header_outcomes.json), [three-reader outcomes and writing cost](acoustic_memory/results.json) |

Use the project checkout and its existing environment on the workstation. The following commands regenerate the central summaries from archived answers, without requesting a GPU. The study uses the project's local audio and dataset caches for integrity checks. The output files keep hashes of their inputs. The paper build includes verification of the earlier controlled results and runs LaTeX and BibTeX.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 0-3 .venv/bin/python final_event_k4/evidence_scope/waveform_control/paired_budget.py
taskset -c 0-3 .venv/bin/python final_event_k4/evidence_scope/reuse_reader/report.py all
taskset -c 0-3 .venv/bin/python final_event_k4/evidence_scope/reuse_reader/secondary.py report
taskset -c 0-3 .venv/bin/python final_event_k4/evidence_scope/reuse_reader/cost.py
taskset -c 0-3 .venv/bin/python final_event_k4/evidence_scope/human_multitopic/results.py
taskset -c 0-3 .venv/bin/python final_event_k4/evidence_scope/human_multitopic/second_score.py report
taskset -c 0-3 .venv/bin/python final_event_k4/evidence_scope/spoken_reference/final_report.py
taskset -c 0-3 .venv/bin/python final_event_k4/evidence_scope/turn_transcript/grade.py backbones
taskset -c 0-3 .venv/bin/python final_event_k4/paper/build_dialogue.py
```

Seed 17, 23 and 41 replicas apply to the question-conditioned writer. The same recording stays paired across methods and seeds. Discovery, decoder transfer and enriched multi-topic cohorts have different sampling and scoring denominators. Interpret scores within their panels. Checkpoint pretraining exposure is unknown. The meeting comparisons use observed human responses and annotated turn boundaries. Human waiting time, CPU transcription, acoustic encodings, gate time and answer-generation time are separate costs.
