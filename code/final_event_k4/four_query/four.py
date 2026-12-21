"""Four acoustic vectors from a question-independent four-bit file."""
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from worker import A, C, D, K
from sources import read, sha
from acoustic import config, state
from positions import SIZES, geometry, uniform
from reader import prompts
from measures import behavioral

HERE = K / "four_query"
BUILD = HERE / "build"


def coefficients(data, bank):
    """Batched form of position_decoder.unpack_coefficients, without full-width expansion."""
    width = bank["center"].numel()
    assert data.dtype == torch.uint8 and data.ndim == 2 and data.size(1) == 8 * width
    lengths = data[:, -2:].int() @ torch.tensor([1, 256], dtype=torch.int32)
    assert lengths.min() == lengths.max()
    n, r, bits = config(width, "q4", int(lengths[0]))
    assert n > 4 and r > 0 and bits == 4
    v = data[:, :(n * r + 1) // 2].to(bank["rms"].device).clone()
    v[:, 8 * width - 2:] = 119
    raw = torch.stack((v & 15, v >> 4), -1).flatten(1)[:, :n*r].view(-1, n, r)
    w = raw.float() - 7
    return w.sign() * (w / 3.4).square() * bank["rms"][:r]


def examples(split):
    if split == "train":
        data = read(D / "training.json")
        return [[q["stem"] for q in c["questions"]] for c in data], np.array(
            [[int(q["yes"]) for q in c["questions"]] for c in data])
    assert split == "dev"
    rows = [c for g in read(D / "mixtures.json")["FSD"][:32] for c in g["clips"][::2]]
    return [c["stems"] for c in rows], np.array([c["bits"] for c in rows])


def sample(m, split, bank):
    root = BUILD / m
    path = root / (split + ".npy")
    proof = read(root / "packets.json")[split]
    assert sha(path) == proof["sha256"]
    x = coefficients(torch.from_numpy(np.load(path, allow_pickle=False)), bank)
    qs, y = examples(split)
    assert x.size(1) == SIZES[m] and x.size(0) == len(qs) == len(y)
    return x, qs, y


def measures(logits):
    """Each clip has a single answer for each current stem and layout."""
    v = np.array(logits, dtype=np.float64).reshape(-1, 4, 4, 2, 2)
    values = behavioral(np.repeat(v[:, :, None], 4, axis=2))
    assert np.array_equal(values["redirect_pair"], values["match_pair"])
    return {key: values[key] for key in ["redirect_pair", "redirect", "yes", "rank"]}


def stats(logits):
    return {k: round(100 * v.mean(), 2) for k, v in measures(logits).items()}


def question_embeddings(x, stems):
    # The answer choices never enter this representation. Use the stem portion of the native template.
    return torch.stack([x.template(q)[1].float().sum(0) for q in stems])


def setup(x, m):
    x.audio = x.prefix = no_reread
    bank = state(m, x.device)
    stems = sorted({q for qs in examples("train")[0] for q in qs})
    assert len(stems) == 49
    text = question_embeddings(x, stems)
    return bank, stems, text


def no_reread(*args, **kwargs):
    raise RuntimeError("Original recording unavailable at retrieval")


class Four(nn.Module):
    """Stem-modulated weights with no path from words to values, offsets or option order."""
    def __init__(self, bank, text, length, blind=False, size=64, locality=4.0):
        super().__init__()
        d = text.shape[1]
        n, r, _ = config(d, "q4", length)
        self.blind = blind
        self.length = length
        self.register_buffer("text_mean", text.mean(0))
        self.register_buffer("basis", bank["basis"][:, :r].T.contiguous())
        self.register_buffer("center", bank["center"])
        self.register_buffer("rms", bank["rms"][:r].clamp_min(1.e-7))
        amp = ((self.rms[:, None] * self.basis).square().sum(0) + self.center.square()).mean().sqrt()
        self.register_buffer("amplitude", amp)
        edges = uniform(n, 4)
        mask = torch.full((4, n), -float(locality))
        for j in range(4):
            mask[j, edges[j]:edges[j+1]] = 0.
        self.register_buffer("prior", mask)
        self.words = nn.Linear(d, size, bias=False)
        self.keys = nn.Linear(r, size, bias=False)
        self.query = nn.Parameter(torch.randn(4, size) * 0.12)
        self.gate = nn.Parameter(torch.ones(4, size) * 0.12)
        self.offset = nn.Parameter(torch.zeros(4, d))
        self.gain = nn.Parameter(torch.zeros(4, d))

    def forward(self, z, text, return_attention=False):
        q = F.normalize(text - self.text_mean, dim=-1) * math.sqrt(text.size(-1))
        if self.blind:
            q = torch.ones_like(q)
        probe = self.query + self.gate * self.words(q)[:, None, :]
        key = self.keys(z / self.rms)
        a = (torch.bmm(probe, key.transpose(1, 2)) / math.sqrt(key.size(-1)) + self.prior).softmax(-1)
        h = torch.bmm(a, z) @ self.basis + self.center
        result = h * (1 + self.gain) + self.offset * self.amplitude
        return (result, a) if return_attention else result


class Direct:
    """Frozen one-call native reader. Pad strictly to the right of the scored token."""
    def __init__(self, x, stems, n, timed):
        self.x = x
        self.pre = x.template(None)[0]
        tails = [x.template(t)[1] for t in prompts(stems)]
        self.tail = pad_sequence(tails, batch_first=True)
        self.last = torch.tensor([len(t)-1 for t in tails], device=x.device) + len(self.pre) + 4
        self.options = {}
        if timed:
            pos, causal = geometry(len(self.pre), uniform(n, 4), self.tail.size(1))
            self.options["attention_mask"] = torch.from_numpy(causal).to(device=x.device, dtype=x.dtype)[None, None]
            self.options["position_ids"] = torch.from_numpy(pos).to(x.device)[None]

    def __call__(self, acoustic, index):
        x = self.x
        assert acoustic.shape == (len(index), 4, x.head.shape[-1])
        batch = len(index)
        seq = torch.cat((self.pre[None].expand(batch, -1, -1), acoustic.to(x.dtype), self.tail[index]), dim=1)
        opts = {k: v.expand(batch, *v.shape[1:]) for k, v in self.options.items()}
        h = x.m.lm.model(inputs_embeds=seq, use_cache=False, **opts).last_hidden_state
        return F.linear(h[torch.arange(batch, device=x.device), self.last[index]], x.head).float()


def encode_stems(vocab, rows, device):
    return torch.tensor([[vocab.index(q) for q in qs] for qs in rows], device=device).flatten()


@torch.no_grad()
def infer(module, reader, z, text, indices, batch=16):
    values = []
    assert len(indices) % len(z) == 0
    k = len(indices) // len(z)
    for i in range(0, len(indices), batch):
        ids = indices[i:i+batch]
        frames = z[torch.arange(i, i+len(ids), device=z.device) // k]
        four = module(frames, text[ids])
        options = (ids[:, None] * 2 + torch.arange(2, device=z.device)).flatten()
        values.append(reader(four.repeat_interleave(2, 0), options).view(-1, 2, 2))
    out = torch.cat(values)
    assert out.isfinite().all()
    return out.view(len(z), k, 2, 2).cpu().numpy()
