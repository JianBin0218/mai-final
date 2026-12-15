# When to Bind a Question to Audio Memory

Multimodal AI Final Project

[Main article](article.pdf) · [With appendix](reuse.pdf) · [A0 poster](poster.pdf) · [Bilingual tour](tour/start.html) · [Interactive examples](explorer.html) · [中文版摘要](../../reuse/README.md) · [中文口試稿](PRESENTATION.md)

This study asks how to answer a new question after discarding the input recording. The first experiment changes which answers a four-vector writer is rewarded for carrying across questions. The second moves the choice of question from ingestion to retrieval while fixing the stored size. A separate procedure chooses a reduced capacity using the decisions on paired examples with their orientation withheld.

- Start with the [offline tour](tour/start.html). Change the first question without changing the recording. Below the main scores, compare all three criteria with and without resampling the six writer fits. A [Python-only check](tour/EXACT.md) uses the complete empirical resampling distribution from the individual answers.
- The [primary plan](../../reuse/PROTOCOL.md) specifies data, development choices, comparison rules and success criteria. The [first study](../study/study.pdf) records the training intervention and its limitations.
- The [follow-up](../../reuse/FOLLOWUP.md) addresses the loss on previously withheld names. It fixes two new source cohorts and compares a per-recording basis with fixed precision, the original frame method and a playable recording at the same byte count. The final tab of the explorer follows each change back to both individual files.
- Open [the continuation demo](explorer.html#tab=suffix&lang=en) to see which requests warrant a second read, what this costs and which correct answers are lost. The [independent human transfer](../../reuse/FIELD.md) uses 80 additional recordings and 320 questions. Both models pass the task checks. Qwen misses the 30% transfer saving target. For [four questions in different orders](explorer.html#tab=suffix&m=qwen&pool=0&case=3221&order=1&lang=en), compare switching to full with starting every request on half.
- [Short generated answers](../../reuse/REPLY.md) use a different output vocabulary on the same records. On 328 new prompts from 164 recordings, Adaptive scores 37.80% and 48.17% versus 39.02% and 49.09% for uncompressed audio. Both pass the [four checks](../../reuse/reply_decision.json). The earlier 396 prompts that motivated this comparison remain separate. Inspect [every generated answer](explorer.html#tab=words&m=dasheng&lang=en), including repeated mistakes. A [separate sensitivity test](explorer.html#tab=words&m=dasheng&item=28&ties=low&lang=en) lets you resolve disagreements between annotators.
- The [conditional verification demo](explorer.html#tab=budget&cert=1&lang=en) uses just unordered response counts and a yes/no threshold question. It includes a downloadable self-contained checker. See [the derivation and scope](../../reuse/AGGREGATE.md).
- The [estimates](../../reuse/estimates.csv) include confidence intervals. The [reproduction guide](REPLAY.md) maps the tables to the underlying records.
- The [command line guide](../../reuse/INTERFACE.md) describes creating, shrinking and reusing an individual record. Real inference requires separately obtained model weights and a compatible runtime.
- The [offline listening demo builder](listen.py) supports a private walkthrough of three paired examples after restoring the source audio.
- No recordings or base model weights are distributed. The explorer works without network access. Its playback option requires the associated source files.

From the archive root, use Linux with Python 3.10, NumPy 2.2.6 and CPU cores 0–3 available.

```sh
sha256sum -c SHA256SUMS
bash final_event_k4/paper/reuse/build.sh cpu
```

Use `bash final_event_k4/paper/reuse/build.sh replay` to rebuild the documents and interactive page as well. This requires the TeX environment described in the reproduction guide. Keep an original copy for file verification.
