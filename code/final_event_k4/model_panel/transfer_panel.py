"""The original training schedule, with the native model's audio-insertion site."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from functools import lru_cache

import torch
from torch import nn
from torch.nn.functional import linear
from torch.nn.utils.rnn import pad_sequence
from score import Native, ROOT, PANEL
from baseline import waveform

sys.path.insert(0, str(ROOT.resolve()))
sys.path.insert(0, str((ROOT / "cross_model").resolve()))
import run
from transfer import run_transfer


class Writer:
    def __init__(self, name):
        self.native = Native(name)
        self.name = name
        self.base = self.native.model
        self.proc = self.native.proc
        if name == "meralion":
            lm = self.base.text_decoder
        elif name == "gemma3n":
            lm = self.base
        elif name == "salmonn":
            lm = self.base.llama_model.base_model.model
        elif name in {"granite", "ultravox", "voxtral"}:
            lm = self.base.language_model
            if name == "granite":
                self.base.enable_adapters()
        else:
            raise ValueError(name)
        self.m = SimpleNamespace(lm=lm, embed=lm.get_input_embeddings())
        self.dtype, self.device = self.m.embed.weight.dtype, self.m.embed.weight.device
        self.head = lm.lm_head.weight[self.native.ids[:2]].detach().contiguous()
        width = self.head.shape[-1]
        self.w = nn.Module()
        self.w.tokens = nn.Parameter(
            torch.randn(4, width, device=self.device)
            * self.m.embed.weight.float().std().item()
        )
        self.w.scale = nn.Parameter(torch.ones(width, device=self.device))
        self.w.bias = nn.Parameter(torch.zeros(width, device=self.device))

    @lru_cache(None)
    @torch.no_grad()
    def template(self, q):
        q = q or ""
        if self.name == "voxtral":
            reference = json.loads((ROOT / "clips.json").read_text())["train"][0][
                "path"
            ]
            content = [
                {"type": "audio", "path": reference},
                {"type": "text", "text": q},
            ]
            ids = (
                self.proc.apply_chat_template([{"role": "user", "content": content}])
                .input_ids[0]
                .to(self.device)
            )
            positions = (ids == self.base.config.audio_token_id).nonzero().flatten()
            assert int(positions[-1] - positions[0]) + 1 == len(positions)
            return self.m.embed(ids[: positions[0]]), self.m.embed(
                ids[positions[-1] + 1 :]
            )
        if self.name == "salmonn":
            return self.proc.left[0], self.proc.tail(q)[0]
        if self.name == "meralion":
            prompt = self.native.chat(
                "Instruction: "
                + q
                + " \nFollow the text instruction based on the following audio: <SpeechHere>"
            )
            placeholder = self.base.config.speech_token_index
        else:
            prompt = self.native.chat(
                "<|audio|>" + ("\n" if self.name == "ultravox" else "") + q
            )
            if self.name == "ultravox":
                batch = self.proc(
                    text=prompt,
                    audio=torch.zeros(16000),
                    sampling_rate=16000,
                    return_tensors="pt",
                )
                start, n = (
                    int(batch.audio_token_start_idx.item()),
                    int(batch.audio_token_len.item()),
                )
                embeddings = self.m.embed(batch.input_ids.to(self.device))[0]
                return embeddings[:start].detach(), embeddings[start + n :].detach()
            placeholder = self.base.config.audio_token_id
        if self.name == "granite":
            ids = self.proc.tokenizer(prompt, return_tensors="pt").input_ids.to(
                self.device
            )
        else:
            ids = self.proc.tokenizer(
                prompt, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(self.device)
        index = (ids[0] == placeholder).nonzero().item()
        return self.m.embed(ids[0, :index]).detach(), self.m.embed(
            ids[0, index + 1 :]
        ).detach()

    @lru_cache(256)
    @torch.no_grad()
    def audio(self, path):
        if self.name == "voxtral":
            content = [
                {"type": "audio", "path": str(path)},
                {"type": "text", "text": ""},
            ]
            ins = self.proc.apply_chat_template(
                [{"role": "user", "content": content}]
            ).to(self.device, self.dtype)
            feats = self.base.get_audio_features(ins.input_features).reshape(
                -1, self.head.shape[-1]
            )
            assert len(feats) == int(
                (ins.input_ids == self.base.config.audio_token_id).sum()
            )
            return feats
        if self.name == "salmonn":
            return self.proc.audio(path)[0]
        if self.name == "meralion":
            prompt = self.native.chat(
                "Instruction:  \nFollow the text instruction based on the following audio: <SpeechHere>"
            )
            batch = self.proc(text=prompt, audios=[waveform(path)]).to(
                self.device, self.dtype
            )
            encoded = self.base.speech_encoder(
                batch.input_features, attention_mask=batch.feature_attention_mask
            ).last_hidden_state
            x = self.base.speech_audio_adapter(self.base.ln_speech(encoded)).flatten(
                0, 1
            )
        elif self.name == "granite":
            batch = self.proc(
                self.native.chat("<|audio|>"),
                torch.from_numpy(waveform(path))[None],
                device="cuda",
                return_tensors="pt",
            ).to(self.device, self.dtype)
            x = self.base.get_audio_features(batch.input_features)[
                batch.input_features_mask
            ]
        elif self.name == "ultravox":
            # Use the official audio tower and projector's exact insertion span.
            batch = self.proc(
                text=self.native.chat("<|audio|>\n"),
                audio=waveform(path),
                sampling_rate=16000,
                return_tensors="pt",
            ).to(self.device)
            encoded = self.base.audio_tower(
                batch.audio_values.to(self.base.audio_tower.dtype),
                audio_len=batch.audio_lens,
            ).last_hidden_state
            projected = self.base.multi_modal_projector(encoded.to(self.dtype))
            x = torch.cat(
                [
                    chunk[: int(n)]
                    for chunk, n in zip(projected, batch.audio_token_len, strict=True)
                ]
            )
        assert x.ndim == 2 and len(x) > 4
        return x.detach().to(self.dtype)

    def sequences(self, z, questions, write=False):
        seqs = []
        for memory, question in zip(z, questions):
            l, r = self.template(question)
            pieces = [l, memory.to(self.dtype), r]
            if write:
                pieces.append(self.w.tokens.to(self.dtype))
            seqs.append(torch.cat(pieces))
        return seqs

    def hidden(self, seqs):
        return self.m.lm.model(
            inputs_embeds=pad_sequence(seqs, batch_first=True), use_cache=False
        ).last_hidden_state

    def write(self, path, questions):
        seqs = self.sequences([self.audio(path)] * len(questions), questions, True)
        h = self.hidden(seqs)
        return (
            torch.stack([h[i, len(s) - 4 : len(s)].float() for i, s in enumerate(seqs)])
            * self.w.scale
            + self.w.bias
        )

    def read(self, latents, questions):
        seqs = self.sequences(latents, questions)
        h = self.hidden(seqs)
        scores = linear(
            torch.stack([h[i, len(s) - 1] for i, s in enumerate(seqs)]), self.head
        )
        config = (
            self.base.config.text_config if self.name == "gemma3n" else self.m.lm.config
        )
        cap = getattr(config, "final_logit_softcapping", None)
        if cap:
            scores = (scores / cap).tanh() * cap
        return (scores / getattr(self.m.lm.config, "logits_scaling", 1)).float()

    @torch.no_grad()
    def verify_native(self, clip):
        q = clip["questions"][0]["stem"] + run.SUFFIX[0]
        path = clip["path"]
        reference = torch.tensor(
            self.native.logits(Path(path), q)[:2], device=self.device
        )
        actual = self.read([self.audio(path)], [q])[0]
        error = (reference - actual).abs().max().item()
        assert error < 0.26 and reference.argmax() == actual.argmax(), (
            reference,
            actual,
        )
        z = self.write(path, [q])
        assert z.shape == (1, 4, self.head.shape[-1]) and z.isfinite().all()
        return dict(native_full_logit_error=error)


def execute(name, stage):
    out = PANEL / name
    passed = json.loads((out / "dev_result.json").read_text())["pass"]
    assert passed == (stage != "explore"), (name, stage, passed)
    revision = json.loads((out / "files.json").read_text())["revision"]
    if name == "gemma3n":
        from gemma_writer import GemmaWriter

        factory = GemmaWriter
    else:
        factory = lambda: Writer(name)
    if stage in {"transfer", "explore"}:
        run_transfer(factory, out, revision)
    elif stage == "axis":
        sys.path.insert(0, str((ROOT / "decision_axis").resolve()))
        from experiment_axis import configure, score_axis

        configure()
        x = factory()
        p = out / str(run.SEED) / "question.pt"
        x.w.load_state_dict(torch.load(p, weights_only=True))
        score_axis(name, x, run.sha(p), output=PANEL / "axis", include_external=False)
    else:
        raise ValueError(stage)
