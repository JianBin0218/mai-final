"""MiDashengLM adapter for the predeclared dev gate and K=4 protocol."""

import csv
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoProcessor
from tqdm import tqdm

sys.path.insert(0, str(Path("final_event_k4").resolve()))
import run
from baseline import waveform
from fetch import REV
from gate import gate_statistics

OUT = run.ROOT / "third_model"
MODEL = run.ROOT / "cache/dasheng"


class DashengExperiment(run.Experiment):
    def __init__(self):
        self.proc = AutoProcessor.from_pretrained(
            MODEL, trust_remote_code=True, local_files_only=True
        )
        self.base, info = AutoModelForCausalLM.from_pretrained(
            MODEL,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        assert not any(
            info[k]
            for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ), info
        self.base.eval().requires_grad_(False)
        self.m = SimpleNamespace(
            lm=self.base.decoder, embed=self.base.get_input_embeddings()
        )
        self.device, self.dtype = self.m.embed.weight.device, self.m.embed.weight.dtype
        tokens = [
            self.proc.tokenizer.encode(letter, add_special_tokens=False)
            for letter in "AB"
        ]
        assert all(len(t) == 1 for t in tokens)
        self.ids = [t[0] for t in tokens]
        self.head = self.m.lm.lm_head.weight[self.ids].detach().contiguous()
        width = self.m.embed.embedding_dim
        self.w = nn.Module()
        self.w.tokens = nn.Parameter(
            torch.randn(4, width, device=self.device)
            * self.m.embed.weight.float().std().item()
        )
        self.w.scale = nn.Parameter(torch.ones(width, device=self.device))
        self.w.bias = nn.Parameter(torch.zeros(width, device=self.device))

    @lru_cache(None)
    def prompt(self, text, with_audio):
        content = [{"type": "audio"}] if with_audio else []
        content.append({"type": "text", "text": text or ""})
        return self.proc.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @lru_cache(None)
    def template(self, text, with_audio=True):
        ids = self.proc.tokenizer(
            self.prompt(text, with_audio), return_tensors="pt"
        ).input_ids.to(self.device)
        e = self.m.embed(ids)[0].detach()
        if not with_audio:
            return e
        index = (ids[0] == self.base.audio_token_id).nonzero().item()
        return e[:index], e[index + 1 :]

    def inputs(self, path, text):
        audio = [waveform(path)] if path is not None else None
        return self.proc(
            text=self.prompt(text, audio is not None),
            audio=audio,
            return_tensors="pt",
        ).to(self.device, self.dtype)

    @lru_cache(None)
    @torch.no_grad()
    def audio(self, path):
        batch = self.inputs(path, "")
        features = self.base._forward_audio_encoder(
            batch.input_values, batch.audio_length
        )
        n = int((batch.input_ids == self.base.audio_token_id).sum())
        assert 4 < n <= features.shape[1]
        return features[0, :n].detach()

    @torch.no_grad()
    def native(self, path, text):
        return (
            self.base(**self.inputs(path, text), use_cache=False)
            .logits[0, -1, self.ids]
            .float()
        )

    @torch.no_grad()
    def verify_native(self, clip):
        path, question = clip["path"], clip["questions"][0]["stem"]
        text = question + run.SUFFIX[0]
        native = self.native(path, text)
        direct = self.read([self.audio(path)], [text])[0]
        err = (native - direct).abs().max().item()
        assert err < 0.26 and native.argmax() == direct.argmax(), (native, direct)
        pre, tail = self.template(question)
        seq = torch.cat((pre, self.audio(path), tail, self.w.tokens.to(self.dtype)))
        reference = self.m.lm.model(
            inputs_embeds=seq[None], use_cache=False
        ).last_hidden_state[0, -4:]
        relative = (
            (self.write(path, [question])[0] - reference).norm() / reference.norm()
        ).item()
        assert relative < 0.04, relative
        return dict(native_full_logit_error=err, cached_writer_relative_error=relative)


@torch.no_grad()
def score_dev():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    dev = Path(os.environ.get("PILOT_ROOT", run.ROOT / "cache/dev"))
    items = json.loads((OUT / "pairs.json").read_text())
    for p, h in json.loads((OUT / "dev_waveforms.json").read_text()).items():
        assert run.sha(dev / p) == h
    x = DashengExperiment()
    text_only = lru_cache(None)(lambda prompt: x.native(None, prompt).tolist())
    rows = []
    for i, item in enumerate(items):
        if item["task"] != "event":
            continue
        a, b = item["options"]
        prompt = f"{item['question']}\nA. {a}\nB. {b}\nAnswer with only A or B."
        for j, path in enumerate(item["clips"]):
            full = x.native(dev / path, prompt).tolist()
            for mode, (aa, bb) in (("full", full), ("text", text_only(prompt))):
                rows.append(
                    dict(
                        group=item["group"],
                        pair=i,
                        path=path,
                        mode=mode,
                        gold=j,
                        A=aa,
                        B=bb,
                    )
                )
    with (OUT / "dev_scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(gate_statistics(), indent=2), flush=True)


if __name__ == "__main__":
    tqdm.monitor_interval = 0
    if sys.argv[1] == "gate":
        score_dev()
    else:
        assert gate_statistics()["pass"], (
            "The frozen development gate must pass before transfer."
        )
        sys.path.insert(0, str((run.ROOT / "cross_model").resolve()))
        from transfer import run_transfer

        run_transfer(DashengExperiment, OUT, REV)
