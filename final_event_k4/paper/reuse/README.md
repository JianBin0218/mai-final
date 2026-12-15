# When to Bind a Question to Audio Memory

[Main article](article.pdf) · [Paper and supplement](reuse.pdf) · [A0 poster](poster.pdf) · [Bilingual tour](tour/start.html) · [Interactive trials](explorer.html) · [中文研究摘要](../../reuse/README.md) · [中文展示講稿](PRESENTATION.md) · [Replication](REPLAY.md)

Can a fixed recording budget preserve answers when the question changes? Training a writer to associate two judgments can make its errors change direction. We use this behavior to bound how often a four-vector memory could answer both sides of a sound substitution correctly. We then store acoustic features before seeing the question and defer the decision until retrieval.

On 80 new source quartets with familiar event names, paired success on changed questions goes from 6.78% to 65.74% for Qwen2-Audio and 5.40% to 69.69% for MiDashengLM. A second experiment controls the record, writer and number of calls, varying only which question the writer receives. A failure with previously withheld names motivates a code fitted separately to each recording. Both models preserve the original paired rate within the five-point margin on 128 further quartets with repeated names and 64 with 35 new names.

On 80 further balanced Clotho-AQA recordings, both readers pass all five task checks. The fraction of pairs answered correctly after changing the question rises from 15.0% to 65.3% and from 22.9% to 83.1%. The combined efficiency and task requirement fails. Savings on Qwen average 28.85% [26.65, 31.03], below the required lower endpoint of 30%. MiDashengLM saves 45.16% [43.52, 46.64]. The separately tested half-file policy passes the task checks on both. We keep the original continuation rule and its failed joint decision.

A separate [short-answer test](../../reuse/reply_decision.json) uses the same file budget for 328 human questions on 164 recordings, including the 80 above. Full Adaptive improves any-reference match from 10.00% to 37.80% and from 24.03% to 48.17% over the original writer. Changes from uncompressed audio are −1.22 [−3.05, 0.61] and −0.91 [−4.27, 2.44] percentage points. Both pass the prespecified five-point retention test. The differences from equal-sized Opus in human-reference accuracy remain uncertain.

## How to see it

Try the [three-minute bilingual tour](tour/start.html). Switch the first question while keeping the same follow-up. The panel under the results checks all three thresholds against the complete empirical bootstrap distribution. A [standard-library program](tour/EXACT.md) calculates these intervals from the saved decisions. Both readers still pass, including when resampling writer fits. This retrospective check leaves the 20,000 draws reported in the paper unchanged.

1. Open the [same-file comparison](explorer.html#tab=read&m=qwen&g=1&s=17&o=0&a=0&b=0&i=0&t=0&lang=en). Switch only the first question. Compare the answers about typing on both recordings. Use the failure search to find where an earlier success is lost.
2. In [the progressive read](explorer.html#tab=suffix&m=qwen&pool=0&filter=1&lang=en), compare corrections with newly introduced errors. The reader starts with half of a 32 or 28 KiB record. On both additional cohorts it saves about 40% of application bytes, with fewer than 0.5% of decisions different from full retrieval. It keeps the entire archive and sometimes evaluates twice. With [both systems caching bytes](explorer.html#tab=suffix&m=qwen&pool=0&case=3221&order=1&lang=en), four binary requests still save 21–27% compared with fetching the entire file just once. Try 2 → 3 → 4 → 1 and compare the answer about the camera. A separate [human test](explorer.html#tab=suffix&m=dasheng&pool=2&lang=en) uses paired questions on a single recording.
3. [Change the question mix](explorer.html#tab=recover&m=dasheng&pool=0&axis=0&mix=60&lang=en). MiDashengLM gains on the original questions overall, but loses ground on ten groups about organs. Move more of the demand onto those questions and inspect a lost pair. The calculation is conditional on the available recordings.
4. Try the [aggregate check](explorer.html#tab=budget&cert=1&cohort=1&lang=en). The checker gets unordered counts and a single yes/no response about the old systems' pooled accuracy on the same sample. A positive answer certifies the three task requirements for all twelve model, cohort and read combinations. This retrospective result assumes a trusted owner and the complementary structure of the benchmark.

5. Compare all [328 generated short answers](explorer.html#tab=words&m=dasheng&lang=en). Select any outcome to inspect the prompts and three human references. For [background insects](explorer.html#tab=words&m=dasheng&item=290&bucket=3&lang=en), the original answer is lost. A [tool noise](explorer.html#tab=words&m=dasheng&item=117&bucket=6&lang=en) illustrates a correction. Click “Add two binary questions” there to inspect the same stored record on three requests.

6. In the [reference sensitivity check](explorer.html#tab=words&m=dasheng&item=28&ties=low&lang=en), choose wind, water or fan. With majority answers fixed, 18 of 119 three-way ties can affect the MiDashengLM difference from full audio. Its worst lower endpoint is −6.10 points. Qwen's is −3.05. These are retrospective checks on the scoring rule.

Open the HTML locally in a browser. Every score and the small conditional checker are embedded. Local playback requires the optional source cache. The [command-line guide](../../reuse/INTERFACE.md) describes actual inference on another audio file.

## Scope and sources

- The [first study](../study/study.pdf) tests which training assignments induce the failure. The new [main protocol](../../reuse/PROTOCOL.md) and [source transfer](../../reuse/FOLLOWUP.md) test delayed question binding and per-recording compression. These are local commitments made before opening their respective test outcomes.
- The [human checks](../../reuse/NATURAL.md) repeat the first questions after changing the code. The [additional 80 recordings](../../reuse/FIELD.md) come from the official training list, used only for evaluation here.
- The [generated response study](../../reuse/OPEN.md) tests a short word or number on the original binary file. A separate [328-question test](../../reuse/REPLY.md) uses the same Direct reader on the recording-specific code. Its mixed-response analysis asks for two binary answers plus a generated one from the same stored file.
- The [answer comparison](../../reuse/CORRECTNESS.md) separates the ability to preserve a full-read decision from the ability to choose requests whose answers improve. The [aggregate proof](../../reuse/AGGREGATE.md) is a check on the observed sample and draws.
- Fixed storage and fixed inference length are different constraints. A full-size archive record uses the bytes of four BF16 vectors. In the main mixtures the two readers process 256 or 51 acoustic inputs. The evidence does not establish the same result with a four-position cap on each model call.

[Data dictionary](../../reuse/DATA.md) · [Estimates and paired intervals](../../reuse/estimates.csv) · [Execution record](../../reuse/RUN_LOG.md) · [Model-free decision checker](../../reuse/one_bit.py)

## Build

Use Linux on CPU cores 0–3, Python 3.10 and NumPy 2.2.6. From the repository or release root run one of these commands. The document build also needs the TeX environment in [REPLAY.md](REPLAY.md).

```sh
s=final_event_k4/paper/reuse
bash "$s/build.sh" cpu
bash "$s/build.sh" replay
```

[reuse.tex](reuse.tex) is the main source. [supplement.tex](supplement.tex) orders the appendices. The manuscript, [poster](poster.tex) and [interactive page](viewer.html) draw from the same recorded comparisons. The [tables](tables.py) and [figures](figures.py) are regenerated by the build. Edit the corresponding source files before a rebuild.
