# Execution and deviations

Times use UTC. All model stages share a physical-device lock. The definitive worker history, including failed attempts, is in [events.jsonl](events.jsonl). Workers within a dispatcher are run serially. Stages and observers wait on process exit events. Higher-level scripts stop on failure.

On 2026-12-12 we froze the selection and training protocol and launched the first Qwen worker at 13:37:43 on physical GPU 0. The pooled projection check was written while the backbone was loading. The external speech check was added during training after checking the availability of event labels. The stronger eight-answer diagnostic and the numerical precision audit are descriptive additions recorded during training. They were all in place before running on the new test audio.

At 14:35:36 UTC the first Qwen worker (PID 1932396) received SIGTERM during the matched fit with seed 53. The signal source is unknown. The event chain stopped, with no downstream inference. We confirmed process exit, revalidated the complete frozen fit design and resumed on the same device at 14:36:09 UTC. [Seventeen completed reports](resume01.json) from before that interruption were retained, with their checkpoints and final training audits verified. The interrupted fit restarted from the shared initialization for that seed. The schedule, data, optimizer, analysis plan and checkpoint rule were unchanged. Stage exit statuses 241 in the initial tmux wrapper and −15 in the child process log refer to the same signal.

## Completed worker stages

All times in this table are UTC, truncated to the second. The restart and all later processes ran serially. The device selector ran again only after the previous worker exited. GPU 0 was an NVIDIA RTX A6000, and GPU 6 an NVIDIA RTX 6000 Ada Generation. The sum of worker lifetimes including the interrupted attempt and model loading was 17.002 hours. This is elapsed process time.

| Stage | Model | GPU | PID | Start | Exit | Status |
|---|---|---:|---:|---|---|---:|
| Training, interrupted | Qwen | 0 | 1932396 | Dec 12 13:37:43 | Dec 12 14:35:36 | −15 |
| Training, resume | Qwen | 0 | 2012169 | Dec 12 14:36:09 | Dec 12 15:22:20 | 0 |
| Training | MiDashengLM | 0 | 2056589 | Dec 12 15:22:26 | Dec 12 16:53:05 | 0 |
| Controlled audio | Qwen | 0 | 2693701 | Dec 12 16:53:10 | Dec 12 21:24:01 | 0 |
| Controlled audio | MiDashengLM | 6 | 259558 | Dec 12 21:24:07 | Dec 13 05:34:52 | 0 |
| DESED | Qwen | 0 | 1400545 | Dec 13 05:35:01 | Dec 13 06:07:35 | 0 |
| DESED | MiDashengLM | 0 | 1460628 | Dec 13 06:07:37 | Dec 13 06:38:51 | 0 |

Each model completed 30 fits with final training audits, 80 paired groups of eight controlled renderings and 32 groups of four unmodified recordings. Peak allocated memory was 18,454 MiB for Qwen and 17,876 MiB for MiDashengLM. The [machine-readable record](execution.json) is reconstructed from start and exit events, verifies model and design identities, checks the hashes of all preserved reports and rejects overlapping workers.

## Analysis record

The two backbones used the same test recordings. After each controlled run had completed, we separately recounted its answers and checked its stored states on CPU while the next scheduled worker ran. We inspected Qwen's controlled results before MiDashengLM finished. All fits were complete and the full test cohorts, held-out prompts, design decisions and DESED scoring plan were already fixed. No additional condition, tuning or replacement run followed inspection.

The long-lived job ran in a persistent terminal with process-exit dependencies. Passive observers sometimes ended before that terminal. We verified that the original worker was still present and attached a new observer. These observer exits did not cause additional model invocations. The only partial training restart was the one documented above.

We verified the training and controlled renderings, in total 192 + 640 WAV files, and all 128 DESED recordings in a separate input-only directory using the existing source files. Both scoring plans reconstructed from the supplied writer weights agreed by hash. We also verified the provenance of each historical checkpoint against its archived training schedule, projection and target classifier. Replaying the release recomputes these links in [reference.json](reference.json).
