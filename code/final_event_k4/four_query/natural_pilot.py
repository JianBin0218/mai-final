"""Explore the existing natural audio subset only. Do not score new recordings here."""
from pathlib import Path
import argparse
import hashlib
import os
import sys

import numpy as np
import torch

from worker import check_guard, load_model, A
from cohorts import BUILD, HERE, read, sha, write_scores, get_scores
from full_width import attention, serialize, FullWidthWriter
from four import Direct, encode_stems, no_reread
from read_fixed import score
from fixed import T, D

ROOT = BUILD / "natural"
DEV = A / "field.json"


def frames(x, m, folder, rows):
    """Keep the historical encoder frames outside of the evaluation archive."""
    folder.mkdir(parents=True, exist_ok=True)
    proof = folder / "encoder.json"
    def each(c):
        return folder / (c["key"] + ".bf16")
    if proof.exists():
        previous = read(proof)
        assert previous["model"] == m
        assert previous["audio"] == [c["wave"] for c in rows]
        assert previous["hashes"] == [sha(each(c)) for c in rows]
        return
    import json
    sigs = []
    for i, c in enumerate(rows):
        p = each(c)
        assert sha(Path(c["path"])) == c["wave"]
        with torch.no_grad():
            raw = x.audio(c["path"]).cpu().contiguous()
            x.audio.cache_clear()
        assert raw.shape[1] == D[m] and raw.dtype == torch.bfloat16 and raw.isfinite().all()
        p.write_bytes(raw.view(torch.uint8).numpy().tobytes())
        sigs.append(sha(p))
        if i % 40 == 0 or i + 1 == len(rows):
            print(m, "historical features", i+1, flush=True)
    proof.write_text(json.dumps(dict(model=m, audio=[r["wave"] for r in rows], hashes=sigs,
                                     device=torch.cuda.get_device_name(), torch=str(torch.__version__))))


def feature(folder, item, m):
    buf = bytearray((folder / (item["key"] + ".bf16")).read_bytes())
    return torch.frombuffer(buf, dtype=torch.bfloat16).view(-1, D[m]).float()


def variants(x, w):
    a = attention(x, w)
    h = a @ x
    # Total scatter of the full recording and the four pooled slots, around their own means.
    pooled = h - h.mean(0)
    scatter = (x - x.mean(0)).square().mean()
    spread = (scatter / pooled.square().mean().clamp_min(1.e-12)).sqrt()
    diffuse = (x - h.mean(0)).square().mean(1)
    rare = torch.softmax(torch.log(a.clamp_min(1.e-20)) + (diffuse/diffuse.mean()).clamp(max=3), dim=-1)
    sharp = torch.softmax(2 * torch.log(a.clamp_min(1.e-20)), dim=-1)
    soft = torch.softmax(.5 * torch.log(a.clamp_min(1.e-20)), dim=-1)
    return dict(wide=h, expand=h + (spread-1)*pooled, partial=h + (spread-1)*pooled*.5,
                sharpen=sharp @ x, soften=soft @ x, rare=rare @ x)


def metrics(rows, x):
    bits = np.array([c["bits"] for c in rows], bool)
    assert bits.shape == (len(x), 4) and np.all(bits.sum(1) == 2)
    yes = x.argmax(-1) == [0, 1]
    hits = (yes & bits[..., None]).sum(1)
    fp = (yes & ~bits[..., None]).sum(1)
    p = (hits * (2 - fp)).mean() * 25.
    return np.round([p, hits.mean()*50, fp.mean()*50], 3)


@torch.no_grad()
def pilot(m):
    rows = read(DEV)["recordings"]
    assert len(rows) == 80 and all(c["key"] == f"f{i:03}" for i,c in enumerate(rows))
    folder = ROOT / m / "field"
    x = load_model(m)
    frames(x, m, folder, rows)
    x.audio = x.prefix = no_reread
    params = FullWidthWriter.from_fixed(m, 17).params
    cache = {}
    for c in rows:
        mat = feature(folder, c, m)
        for kind,h in variants(mat, params).items():
            cache.setdefault(kind, bytearray()).extend(serialize(h, params))
    stems = [r["stems"] for r in rows]
    vocab = sorted({s for row in stems for s in row})
    ids = encode_stems(vocab, stems, x.device)
    outputs = {}
    for ratio in (1., 2., 0.5):
        reader = Direct(x, vocab, int(round(ratio*T[m])), True)
        for kind in (list(cache) if ratio == 1. else ["wide","partial"]):
            tag = kind if ratio == 1. else f"{kind}_{ratio}"
            raw = np.frombuffer(cache[kind], dtype="u1").reshape(len(rows), 8*D[m])
            outputs[tag] = score(reader, m, raw, ids, batch=12)
            print(m,tag,"P hit false+",metrics(rows,outputs[tag]),flush=True)
        del reader
    write_scores(folder / "pilot.npz", outputs, dict(source=sha(DEV), script=sha(Path(__file__)),
                encoder=sha(folder/"encoder.json"), seed=17, calls_per_request=1))


if __name__ == "__main__":
    check_guard()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=T)
    args = parser.parse_args()
    pilot(args.model)
