"""Transfer the original four-query writer training and evaluation to the Phi backbone."""

import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers import AutoProcessor, DynamicCache
from phi4mm.configuration_phi4mm import Phi4MMConfig
from phi4mm.processing_phi4mm import _AUDIO_SPECIAL_TOKEN, _AUDIO_SPECIAL_TOKEN_ID
from phi4mm.modeling_phi4mm import Phi4MMForCausalLM

sys.path.insert(0, str(Path("final_event_k4").resolve()))
import run
from baseline import waveform
from fetch_phi import REV

ROOT = run.ROOT
OUT = ROOT / "cross_model"
MODEL = ROOT / "cache/phi4mm"


class PhiExperiment(run.Experiment):
    def __init__(self):
        self.proc = AutoProcessor.from_pretrained(
            MODEL, trust_remote_code=True, local_files_only=True
        )
        config = Phi4MMConfig.from_pretrained(MODEL)
        config._attn_implementation = "sdpa"
        model, load_info = Phi4MMForCausalLM.from_pretrained(
            MODEL,
            config=config,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
            output_loading_info=True,
        )
        assert not any(
            load_info[k]
            for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ), load_info
        model.set_lora_adapter("speech")
        model.eval().requires_grad_(False)
        self.m = SimpleNamespace(lm=model, embed=model.model.embed_tokens)
        self.device, self.dtype = self.m.embed.weight.device, self.m.embed.weight.dtype
        tokens = [
            self.proc.tokenizer.encode(letter, add_special_tokens=False)
            for letter in "AB"
        ]
        assert all(len(t) == 1 for t in tokens)
        self.ids = [t[0] for t in tokens]
        self.head = model.lm_head.weight[self.ids].detach().contiguous()
        width = self.m.embed.embedding_dim
        self.w = nn.Module()
        self.w.tokens = nn.Parameter(
            torch.randn(4, width, device=self.device)
            * self.m.embed.weight.float().std().item()
        )
        self.w.scale = nn.Parameter(torch.ones(width, device=self.device))
        self.w.bias = nn.Parameter(torch.zeros(width, device=self.device))
        assert all(not p.requires_grad for p in model.parameters())

    @staticmethod
    def prompt(text, audio):
        return "<|user|>" + audio + (text or "") + "<|end|><|assistant|>"

    @lru_cache(None)
    def template(self, text, with_audio=True):
        s = self.prompt(text, _AUDIO_SPECIAL_TOKEN if with_audio else "")
        ids = self.proc.tokenizer(s, return_tensors="pt").input_ids.to(self.device)
        e = self.m.embed(ids)[0].detach()
        if not with_audio:
            return e
        i = (ids[0] == _AUDIO_SPECIAL_TOKEN_ID).nonzero().item()
        return e[:i], e[i + 1 :]

    def inputs(self, path, text):
        return self.proc(
            text=self.prompt(text, "<|audio_1|>"),
            audios=[(waveform(path), 16000)],
            return_tensors="pt",
        ).to(self.device)

    @lru_cache(None)
    @torch.no_grad()
    def audio(self, path):
        batch = self.inputs(path, "")
        x = self.m.lm.model.embed_tokens_extend.audio_embed.get_audio_features(
            batch.input_audio_embeds.to(self.dtype),
            batch.get("audio_attention_mask"),
            "speech",
        )
        n = int(batch.audio_embed_sizes.item())
        assert x.size(1) >= n and n > 4
        return x[0, :n].detach()

    @lru_cache(None)
    @torch.no_grad()
    def prefix(self, path):
        pre, _ = self.template(None)
        e = torch.cat((pre, self.audio(path)))[None]
        kv = self.m.lm.model(
            inputs_embeds=e, past_key_values=DynamicCache(), use_cache=True
        ).past_key_values
        return [(k.detach().cpu(), v.detach().cpu()) for k, v in kv.to_legacy_cache()]

    @torch.no_grad()
    def verify_native(self, clip):
        path = clip["path"]
        text = clip["questions"][0]["stem"] + run.SUFFIX[0]
        batch = self.inputs(path, text)
        native = self.m.lm(**batch, use_cache=False).logits[0, -1, self.ids].float()
        # Native forward selects the pretrained speech LoRA, which PEFT also marks trainable.
        self.m.lm.requires_grad_(False)
        direct = self.read([self.audio(path)], [text])[0]
        delta = float((native - direct).abs().max())
        assert delta < 0.26 and native.argmax() == direct.argmax(), (native, direct)
        question = clip["questions"][0]["stem"]
        pre, tail = self.template(question)
        seq = torch.cat((pre, self.audio(path), tail, self.w.tokens.to(self.dtype)))
        reference = self.m.lm.model(
            inputs_embeds=seq[None], use_cache=False
        ).last_hidden_state[0, -4:]
        z = self.write(path, [question])[0]
        err = float((z - reference).norm() / reference.norm())
        assert err < 0.04, err
        return dict(native_full_logit_error=delta, cached_writer_relative_error=err)


if __name__ == "__main__":
    from transfer import run_transfer
    run_transfer(PhiExperiment, OUT, REV)
