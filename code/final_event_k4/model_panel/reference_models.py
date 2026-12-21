"""Evaluate the original four checkpoints with the two identical development prompts."""

import os
from pathlib import Path
import sys
from transformers import AutoProcessor
from baseline import waveform

ROOT = Path("final_event_k4")
NAMES = {
    "qwen": "Qwen2-Audio",
    "phi": "Phi-4-multimodal",
    "dasheng": "MiDashengLM-7B",
    "voxtral": "Voxtral-Mini-3B-2507",
}


def load(name, folder, opts):
    if name == "phi":
        sys.path.insert(0, str((ROOT / "cross_model").resolve()))
        from run_phi import PhiExperiment

        x = PhiExperiment()
        model, proc = x.m.lm, x.proc

        def inputs(path, q):
            if path:
                return x.inputs(path, q)
            return proc(text=x.prompt(q, ""), return_tensors="pt").to(model.device)
    elif name == "dasheng":
        sys.path.insert(0, str((ROOT / "third_model").resolve()))
        from run_dasheng import DashengExperiment

        x = DashengExperiment()
        model, proc = x.base, x.proc
        inputs = x.inputs
    elif name == "voxtral":
        from transformers import VoxtralForConditionalGeneration, VoxtralProcessor

        folder = ROOT / "cache/voxtral"
        proc = VoxtralProcessor.from_pretrained(folder)
        model = VoxtralForConditionalGeneration.from_pretrained(
            folder, attn_implementation="sdpa", **opts
        )

        def inputs(path, q):
            content = ([{"type": "audio", "path": str(path)}] if path else []) + [
                {"type": "text", "text": q}
            ]
            return proc.apply_chat_template([{"role": "user", "content": content}]).to(
                model.device, model.dtype
            )
    else:
        from transformers import Qwen2AudioForConditionalGeneration

        folder = Path(os.environ["MAI_MODEL_DIR"])
        proc = AutoProcessor.from_pretrained(folder)
        model = Qwen2AudioForConditionalGeneration.from_pretrained(folder, **opts)

        def inputs(path, q):
            content = ([{"type": "audio", "audio_url": str(path)}] if path else []) + [
                {"type": "text", "text": q}
            ]
            prompt = proc.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            kw = dict(audios=[waveform(path)], sampling_rate=16000) if path else {}
            batch = proc(text=prompt, return_tensors="pt", **kw).to(model.device)
            if path:
                batch["input_features"] = batch.input_features.to(model.dtype)
            return batch

    def score(path, q, ids):
        v = model(**inputs(path, q), use_cache=False).logits[0, -1, ids].float()
        assert v.isfinite().all()
        return v.tolist()

    return proc, model, score
