"""Matched canonical and literal-answer development probes for the decoder panel."""

import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import pandas  # noqa: F401 - Initialize before adding the repo, which has a historical bottleneck.py.
import torch
from transformers import AutoProcessor

ROOT = Path("final_event_k4")
PANEL = ROOT / "model_panel"
DEV = ROOT / "third_model"
sys.path.insert(0, str(DEV.resolve()))
sys.path.insert(0, str(Path.cwd()))
from baseline import waveform
from gate import gate_statistics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Native:
    def __init__(self, name):
        self.name = name
        folder = ROOT / "cache/panel" / name
        opts = dict(
            local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16
        )
        if name == "meralion":
            from transformers import AutoModelForSpeechSeq2Seq

            self.proc = AutoProcessor.from_pretrained(folder, trust_remote_code=True)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                folder, trust_remote_code=True, **opts
            )
        elif name == "granite":
            from transformers import GraniteSpeechForConditionalGeneration

            self.proc = AutoProcessor.from_pretrained(folder)
            # The base and its speech LoRA live in the same pinned directory.
            base = folder.parent / "granite_base"
            base.mkdir(exist_ok=True)
            for path in folder.iterdir():
                link = base / path.name
                if not path.name.startswith("adapter_") and not link.exists():
                    link.symlink_to(path.resolve())
            self.model = GraniteSpeechForConditionalGeneration.from_pretrained(
                base, **opts
            )
            self.model.load_adapter(str(folder.resolve()), adapter_name="speech")
            assert self.model._hf_peft_config_loaded
        elif name == "gemma3n":
            from transformers import Gemma3nForConditionalGeneration

            self.proc = AutoProcessor.from_pretrained(folder)
            self.model = Gemma3nForConditionalGeneration.from_pretrained(folder, **opts)
        else:
            if name in {"qwen", "phi", "dasheng", "voxtral"}:
                from reference_models import load
            else:
                from legacy import load

            self.proc, self.model, self.legacy_score = load(name, folder, opts)
        self.model.eval().requires_grad_(False)
        self.tok = self.proc.tokenizer
        self.ids = []
        for s in ["A", "B", "Yes", "No"]:
            ids = self.tok.encode(s, add_special_tokens=False)
            assert len(ids) == 1, (s, ids)
            self.ids.append(ids[0])
        assert len(set(self.ids)) == 4

    def chat(self, content):
        messages = [{"role": "user", "content": content}]
        if self.name == "granite":
            system = "Knowledge Cutoff Date: April 2024.\nToday's Date: April 9, 2025.\nYou are Granite, developed by IBM. You are a helpful AI assistant"
            messages.insert(0, {"role": "system", "content": system})
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    @lru_cache(16)
    def logits(self, path, question):
        audio = waveform(path) if path is not None else None
        if self.name == "meralion":
            prompt = self.chat(
                "Instruction: "
                + question
                + (
                    " \nFollow the text instruction based on the following audio: <SpeechHere>"
                    if audio is not None
                    else ""
                )
            )
            ins = (
                self.proc(text=prompt, audios=[audio])
                if audio is not None
                else self.tok(prompt, add_special_tokens=False, return_tensors="pt")
            )
        elif self.name == "granite":
            self.model.enable_adapters() if audio is not None else self.model.disable_adapters()
            prompt = self.chat(("<|audio|>" if audio is not None else "") + question)
            wav = torch.from_numpy(audio)[None] if audio is not None else None
            ins = self.proc(prompt, wav, device="cuda", return_tensors="pt")
        elif self.name == "gemma3n":
            content = ([{"type": "audio", "audio": str(path)}] if path else []) + [
                {"type": "text", "text": question}
            ]
            chat = [{"role": "user", "content": content}]
            prompt = self.proc.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True
            )
            ins = self.proc(
                text=prompt,
                audio=[audio] if path else None,
                return_tensors="pt",
                add_special_tokens=False,
            )
        else:
            return self.legacy_score(path, question, self.ids)
        # BatchEncoding.to(dtype) does not preserve integer IDs in all versions.
        ins = {
            k: v.to(
                device="cuda",
                dtype=self.model.dtype if v.is_floating_point() else v.dtype,
            )
            for k, v in ins.items()
        }
        vals = self.model(**ins, use_cache=False).logits[0, -1, self.ids].float()
        assert torch.isfinite(vals).all()
        return vals.tolist()


@torch.inference_mode()
def gate(name):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    root = ROOT / "cache/dev"
    for p, h in json.loads((DEV / "dev_waveforms.json").read_text()).items():
        assert digest(root / p) == h
    x = Native(name)
    text = lru_cache(None)(lambda q: x.logits(None, q))
    for literal in (False, True):
        out = PANEL / name
        if literal:
            out /= "literal"
        out.mkdir(parents=True, exist_ok=True)
        (out / "protocol.txt").write_bytes((PANEL / "protocol.txt").read_bytes())
        rows = []
        for i, item in enumerate(json.loads((DEV / "pairs.json").read_text())):
            if item["task"] != "event":
                continue
            a, b = item["options"]
            prompt = item["question"] + (
                "\nAnswer with only Yes or No."
                if literal
                else f"\nA. {a}\nB. {b}\nAnswer with only A or B."
            )
            for j, path in enumerate(item["clips"]):
                for mode, raw in (
                    ("full", x.logits(root / path, prompt)),
                    ("text", text(prompt)),
                ):
                    ab = (raw[2:] if a == "yes" else raw[:1:-1]) if literal else raw[:2]
                    rows.append(
                        dict(
                            group=item["group"],
                            pair=i,
                            path=path,
                            mode=mode,
                            gold=j,
                            A=ab[0],
                            B=ab[1],
                        )
                    )
        with (out / "dev_scores.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        result = gate_statistics(out, DEV / "pairs.json")
        (out / "audit.json").write_text(
            json.dumps(
                dict(
                    ids=x.ids,
                    pairs=digest(DEV / "pairs.json"),
                    waveforms=digest(DEV / "dev_waveforms.json"),
                    files=digest(PANEL / name / "files.json"),
                    format="literal" if literal else "letter",
                ),
                indent=2,
            )
            + "\n"
        )
        print(name, "literal" if literal else "canonical", result, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        gate(sys.argv[1])
    elif sys.argv[2] == "split-store":
        from voxtral_store.evaluate import evaluate

        evaluate(sys.argv[1], sys.argv[3])
    elif sys.argv[2] == "axis-sweep":
        from axis_panel import sweep

        sweep(sys.argv[1])
    elif sys.argv[2] == "literal-test":
        from literal_test import score

        score(sys.argv[1])
    else:
        from transfer_panel import execute

        execute(*sys.argv[1:])
