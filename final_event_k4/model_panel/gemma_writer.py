"""Preserve Gemma 3n's token-dependent inputs to each decoder layer."""

from dataclasses import dataclass
from functools import lru_cache
import json
import torch
from torch.nn.utils.rnn import pad_sequence
from transfer_panel import Writer, ROOT
from baseline import waveform


@dataclass
class Sequence:
    embeds: torch.Tensor
    per_layer: torch.Tensor

    def __len__(self):
        return self.embeds.size(0)


class Captured(Exception):
    """Stop after the official multimodal model has assembled the decoder inputs."""


class GemmaWriter(Writer):
    def __init__(self):
        super().__init__("gemma3n")
        self.text = self.base.model.language_model
        self.reference = json.loads((ROOT / "clips.json").read_text())["train"][0][
            "path"
        ]

    @torch.no_grad()
    def parts(self, path, question):
        content = [
            {"type": "audio", "audio": str(path)},
            {"type": "text", "text": question},
        ]
        prompt = self.proc.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        batch = self.proc(
            text=prompt,
            audio=[waveform(path)],
            return_tensors="pt",
            add_special_tokens=False,
        )
        ins = {
            k: v.to(
                device=self.device,
                dtype=self.dtype if v.is_floating_point() else v.dtype,
            )
            for k, v in batch.items()
        }
        pos = (
            (ins["input_ids"][0] == self.base.config.audio_token_id).nonzero().flatten()
        )
        start, end = int(pos[0]), int(pos[-1]) + 1
        assert end - start == len(pos)
        captured = {}

        def tap(module, args, kwargs):
            captured.update(
                embeds=kwargs["inputs_embeds"][0],
                per_layer=kwargs["per_layer_inputs"][0],
            )
            raise Captured()

        h = self.text.register_forward_pre_hook(tap, with_kwargs=True)
        try:
            self.base(**ins, use_cache=False)
        except Captured:
            pass
        finally:
            h.remove()
        e, p = captured["embeds"], captured["per_layer"]
        assert torch.equal(p[start:end], p[start : start + 1].expand_as(p[start:end]))
        return e[start:end].clone(), (
            e[:start].clone(),
            e[end:].clone(),
            p[:start].clone(),
            p[end:].clone(),
            p[start : start + 1].clone(),
        )

    @lru_cache(256)
    def audio(self, path):
        return self.parts(path, "")[0]

    @lru_cache(128)
    def template(self, question):
        return self.parts(self.reference, question or "")[1]

    def sequences(self, z, questions, write=False):
        seqs = []
        for latent, q in zip(z, questions):
            left, right, pl, pr, slot = self.template(q)
            extra = self.w.tokens.to(self.dtype) if write else left[:0]
            e = torch.cat((left, latent.to(self.dtype), right, extra))
            p = torch.cat(
                (
                    pl,
                    slot.expand(len(latent), -1, -1),
                    pr,
                    slot.expand(len(extra), -1, -1),
                )
            )
            seqs.append(Sequence(e, p))
        return seqs

    def hidden(self, seqs):
        return self.text(
            inputs_embeds=pad_sequence([s.embeds for s in seqs], batch_first=True),
            per_layer_inputs=pad_sequence(
                [s.per_layer for s in seqs], batch_first=True
            ),
            use_cache=False,
        ).last_hidden_state
