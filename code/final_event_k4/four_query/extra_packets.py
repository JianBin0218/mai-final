"""Encode the additional training sources once. Evaluation has no access to this cache."""
import json
import numpy as np
import torch
from worker import A, K
from acoustic import state
from memory import write_record
from sources import read, sha, save
from four import BUILD, coefficients
from expand import OUT


@torch.no_grad()
def encode(x, m, varied=False):
    root = BUILD / m
    name = "varied" if varied else "extra"
    folder = OUT.parent/"varied" if varied else OUT
    path = root / (name+".npy")
    meta = root / (name+".json")
    if varied:
        assert sha(folder / "waves.json")=="897a38c19d2f89f610d8a8d4873e547704bcbcd17338a176f185d35bb4f7e411"
    items = read(folder / "waves.json")
    provenance = dict(waves=sha(folder/"waves.json"), sources=sha(OUT/"sources.json"),
                      pca=sha(A/m/"frame_pca.npz"))
    if path.is_file() and meta.is_file():
        info = read(meta)
        assert info["inputs"] == provenance and sha(path) == info["packets"]
        return
    bank = state(m, x.device)
    blocks = []
    for start in range(0, len(items), 48):
        group = items[start:start+48]
        target = root / ("varied_encoding" if varied else "encoding") / f"{start:04}.npz"
        target.parent.mkdir(exist_ok=True)
        if not target.is_file():
            values = []
            for r in group:
                wave = folder/r["name"]
                assert sha(wave) == r["wave"]
                a = x.audio(str(wave))
                assert torch.isfinite(a).all() and a.dtype == torch.bfloat16
                values.append(write_record(a,bank).cpu().numpy())
            x.audio.cache_clear()
            with target.with_suffix(".part").open("wb") as f:
                np.savez(f, packets=np.stack(values), inputs=json.dumps(provenance, sort_keys=True))
            target.with_suffix(".part").replace(target)
        with np.load(target,allow_pickle=False) as chunk:
            assert json.loads(str(chunk["inputs"])) == provenance
            blocks.append(chunk["packets"])
        print(m, "training-only packets", start+len(group), "of", len(items), flush=True)
    packets = np.concatenate(blocks)
    assert packets.shape == (len(items), x.m.embed.embedding_dim*8)
    np.save(path,packets,allow_pickle=False)
    save(meta,dict(model=m,inputs=provenance,packets=sha(path),device=torch.cuda.get_device_name(),
                   peak_MiB=torch.cuda.max_memory_allocated()//2**20))


def add_training(m, bank, train, varied=False):
    z, stems, target = train
    root = BUILD/m
    name = "varied" if varied else "extra"
    folder = OUT.parent/"varied" if varied else OUT
    items = read(folder/"waves.json")
    index = np.array([r["index"] for r in items])
    assert np.array_equal(index, np.tile(np.arange(len(z)), len(index)//len(z)))
    values = np.load(root/(name+".npy"),allow_pickle=False)
    raw = torch.from_numpy(values)
    # Split before decoding to avoid holding all transient coefficient buffers at once.
    blocks = [z]+[coefficients(chunk, bank) for chunk in raw.split(32)]
    return torch.cat(blocks), stems+[stems[k] for k in index], np.concatenate([target,target[index]])
