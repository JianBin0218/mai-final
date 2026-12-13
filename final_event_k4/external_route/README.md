# External transfer with paraphrases and absence questions

The FSD archive and its two ESC-fitted components were transferred unchanged to the recorded DESED corpus. The 128 clips had been evaluated in older studies. Eight frozen source quartets were used for format-specific development gates and 24 quartets (96 recordings) for test. Each clip was written twice, once per first event, and each record answered all eligible variations in both layouts. The three writer seeds were averaged before resampling quartets. No new fitting used DESED. The text relation classifier only saw the two question strings.

| Backbone | First event paraphrase, writer → routed | Independent event paraphrase, writer → routed | Follow-up difference [95% quartet interval] | Full-audio independent paraphrase |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-Audio | 75.1% → 55.2% | 49.8% → 52.3% | +2.5 [−3.0, +8.5] | 72.7% |
| MiDashengLM | 83.4% → 88.0% | 50.9% → 88.0% | +37.2 [+30.4, +43.5] | 89.6% |

MiDashengLM passed the prespecified practical transfer endpoint. Its always-acoustic and exact-lookup policies also scored 88.0% on both types of positive paraphrase. The separate endpoint requiring better first-paraphrase accuracy than exact lookup failed on both models. Inverting an old decision is a different operation: on MiDashengLM's eligible absence questions, exact lookup scored 69.3%, semantic routing 81.8%, and a gold relation 87.8%. Qwen failed the absence development gate, so that test format remains unevaluated for Qwen.

Qwen's text-only classifier recognized none of the ten same-event paraphrases and classified 80 of 180 independent alternate pairs as semantic opposites. MiDashengLM recognized eight of ten equivalent pairs, seven of ten opposite pairs and all 180 independent pairs. These counts describe unique text pairs, not independent audio samples. On positive follow-ups, exchanging only the stored acoustic payload reduced routed accuracy by 5.7 points [1.0, 12.0] for Qwen and 76.0 [67.2, 84.4] for MiDashengLM. Qwen's always-acoustic follow-up was 55.2%, so even perfect linguistic routing leaves a substantial acoustic gap. Only ten event concepts and fixed English phrasings were tested.

Run external_route/run.sh with an idle physical GPU from the project root or run metrics.py with the study Python for CPU verification. It verifies all expected records, question variants, answers, donors, both option layouts, branches, fixed model components and gate-dependent exclusions. The raw text-only judgments are stored in each model's routes.json. The optional --semantic switch on split_store/use_store.py ask uses exactly the frozen text classifier evaluated here. Exact-match routing remains the default.
