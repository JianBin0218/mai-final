# Independent reader queries with Phi-4-multimodal

This experiment transfers the original question-conditioned writer to [Microsoft Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct/tree/93f923e1a7727d1c4f446756212d9d3e8fcc5d81). The original training schedule, four trainable input vectors, train-only scale calibration and A/B prompts are shared with Qwen2-Audio. Phi keeps its native Conformer, projection and frozen speech LoRA in both passes. Different decoder widths mean that the same K gives different memory sizes. The same trained writer per seed is carried to all five test conditions.

[Results by seed](comparison.csv) are proportions. [Group-bootstrap results](results.json) include the paired between-model differences and full-audio controls. Each trial identifies the reader target. The old prediction is the matched prediction for the other target with the same waveform and layout. Each saved Phi memory contributes four reads across two target questions and two layouts. Cases with conflicting event labels, reversed answer order, and the answer-yes frequency help distinguish answer persistence from agreement induced by the task or option labels. The frozen [protocol](protocol.txt) specifies the contrasts. The [exploratory diagnostic](diagnostic.txt) compares repeat rates to agreement expected from prompt-specific response frequencies and checks sensitivity of full-audio Phi to response format. [Format-control estimates](format_results.json) include intervals against the original bare-letter full-audio baseline.

## Findings

Under matched A/B layouts, the three-seed mean repeat rate on sequential ESC, domestic DESED, and equal-level urban mixtures was 99.0%, 97.5%, and 97.9% for Qwen, and 74.2%, 71.3%, and 71.2% for Phi. On ESC, Phi's repeat rate fell to 47.1% when the later read used the opposite answer layout. Its matched paired accuracy was 9.4%, compared with 10.3% after redirection. The restricted dog/engine set showed a 7.0-point matched advantage for Phi (95% source-group interval 4.3 to 9.7). All five conditions are shown side by side in the [manuscript](../paper/audio_memory.pdf).

In the full-audio Phi control, the original bare-letter and the alternate pooled-letter scores were both 3.5% paired accuracy on ESC. The direct yes/no prompt generated a positive decision on 99.6% of ESC trials. These controls limit what a high repeat rate can establish about loss of acoustic information.

## Reproduce

Start at the repository root with the study environment and reconstructed audio described in [the project guide](../README.md). The standalone analysis reads the original Qwen logits and the new Phi logits and checks all trial keys against the source manifests. It runs on CPU.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python final_event_k4/cross_model/analyze.py

For GPU replay, install the Phi-specific dependencies into a separate directory under the data volume. This preserves the original Qwen environment. The following versions were used with PyTorch 2.5.1+cu121 and Python 3.10.

    export TMPDIR="$PWD/final_event_k4/tmp" UV_CACHE_DIR="$PWD/final_event_k4/cache/uv" RAYON_NUM_THREADS=2
    mkdir -p "$TMPDIR" "$UV_CACHE_DIR"
    dep="$PWD/final_event_k4/cache/phi_deps"
    taskset -c 0-3 uv pip install --python .venv/bin/python --target "$dep" --no-deps transformers==4.48.2 peft==0.13.2 pillow==11.1.0 backoff==2.2.1
    taskset -c 0-3 uv pip install --python .venv/bin/python --target "$dep" --no-deps --index-url https://download.pytorch.org/whl/cu121 torchvision==0.20.1+cu121
    taskset -c 0-3 .venv/bin/python final_event_k4/cross_model/fetch_phi.py

Select an idle physical GPU, and invoke the launcher sequentially once for each seed. It rejects an occupied GPU or an existing GPU process for this user. A matching checkpoint is reused for scoring. A study copy without the seed output directory trains the writer from scratch. Archived Qwen logits are sufficient for the comparison.

    bash final_event_k4/cross_model/launch.sh 5 17
    bash final_event_k4/cross_model/launch.sh 5 23
    bash final_event_k4/cross_model/launch.sh 5 41
    bash final_event_k4/cross_model/launch.sh 5 17 format_control

The five evaluation conditions contain 128 ESC and 128 DESED clips, 160 equal-level and 160 unequal-level urban mixtures from the same sources, and 112 additional dog/engine mixtures. Intervals resample whole source quartets, with the same group draws across models and seeds and stratification by fold for urban conditions. They are conditional on the three fitted seeds. Full-audio measurements are computed once per backbone on the same prompts.
