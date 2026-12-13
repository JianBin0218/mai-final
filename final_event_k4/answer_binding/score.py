"""Score all four writer choices on a single waveform. One process per backbone."""
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from design import D, K, SEEDS, files, inventory, prompts, read, save, setup, sha, wanted

sys.path.insert(0, str((K / "repair").resolve()))
from experiment import configure, load_model, run


def bank(m, seed):
    model, axis, probe = files(m, seed)
    with np.load(probe, allow_pickle=False) as a:
        assert str(a["checkpoint"]) == sha(model) and int(a["seed"]) == seed
        ridge = {k: (w, b) for k,w,b in zip(a["labels"], a["ridge"], a["ridge_bias"])}
    params = torch.load(axis, weights_only=True, map_location="cuda:0")
    d,u,t = (params[k] for k in ("axis", "sham", "threshold"))
    assert abs(d @ u) < 1e-5 and abs(d.norm()-1) < 1e-5 and abs(u.norm()-1) < 1e-5
    return torch.load(model, weights_only=True, map_location="cuda:0"), d, u, t, ridge


def logits(x, pairs, texts, chunk):
    out = []
    for i in range(0, len(pairs), chunk):
        batch = pairs[i:i+chunk]
        vals = x.read([z for z,_ in batch], [texts[k] for _,k in batch])
        assert torch.isfinite(vals).all()
        out.extend(vals.tolist())
    return out


def score_clip(x, c, banks):
    assert sha(Path(c["path"])) == c["wave"]
    writers, readers = prompts(c)
    for i, stem in enumerate(c["stems"]):
        for o in (0,1):
            assert readers[f"canonical/{i}/{o}"] == stem + run.SUFFIX[o]
    path = c["path"]
    full = logits(x, [(x.audio(path),k) for k in readers], readers, 4)
    payload = dict(path=path, full=dict(zip(readers,full)), states=[])
    for seed, (weights, d, u, t, ridge) in banks.items():
        x.w.load_state_dict(weights)
        all_z = x.write(path, [s for v in writers.values() for s in v]).reshape(3,4,-1)
        coords = (all_z @ d - t).tolist()
        z = all_z[0]
        delta = z[[1,0,3,2]] - z
        shift = delta @ d
        control = shift.abs() * torch.where(delta @ u >= 0, 1., -1.)
        edit = z + shift[:,None] * d
        sham = z + control[:,None] * u
        center = z - (z @ d - t)[:,None] * d
        assert torch.allclose((edit-z).norm(dim=1), (sham-z).norm(dim=1), atol=5e-5, rtol=5e-4)
        assert ((edit-z[[1,0,3,2]]) @ d).abs().max() < 2e-4
        states = dict(original=z, edit=edit, sham=sham)
        arrays = {a: arr.cpu().numpy() for a,arr in dict(**states, center=center).items()}
        for w in range(4):
            keys = [k for k in readers if wanted(k,w)]
            assert len(keys) == 18
            # Score all three variants of each prompt in the same batch.
            pairs = [(mat[w].view(4,-1), k) for k in keys for mat in states.values()]
            scores = logits(x, pairs, readers, 54)
            probes = {}
            for r, stem in enumerate(c["stems"]):
                if r//2 != w//2 and stem in ridge:
                    weight,bias = ridge[stem]
                    probes[r] = {arm:float(arr[w] @ weight + bias) for arm,arr in arrays.items()}
            payload["states"].append(dict(seed=seed, w=w, shift=float(shift[w]), control=float(control[w]),
                coord={k:arr[w] for k,arr in zip(writers,coords)}, ridge=probes,
                hashes={k:run.tensor_id(v[w]) for k,v in states.items()},
                logits={arm:dict(zip(keys, scores[j::3])) for j,arm in enumerate(states)}))
    x.prefix.cache_clear()
    x.audio.cache_clear()
    return payload


@torch.no_grad()
def main(m):
    assert len(os.sched_getaffinity(0)) <= 4 and torch.cuda.device_count() == 1
    configure()
    torch.cuda.set_per_process_memory_fraction(21000*2**20 / torch.cuda.get_device_properties(0).total_memory, 0)
    lock = setup()
    root = D / m
    root.mkdir(exist_ok=True)
    print("Loading", m, lock, flush=True)
    x, meta, source = load_model(m)
    banks = {s:bank(m,s) for s in SEEDS}
    assert run.SEED == 17 and source == sha(files(m,17)[0])
    groups = {}
    for c in inventory():
        groups.setdefault((c["domain"], c["group"]), []).append(c)
    outputs = {}
    for (domain, g), clips in groups.items():
        assert len(clips)==4
        out = root / f"{domain}-{g:02d}.json.gz"
        if not out.exists():
            payload = dict(model=m, design=lock, domain=domain, group=g,
                           clips=[score_clip(x,c,banks) for c in clips])
            part = out.with_suffix(".part")
            part.write_bytes(gzip.compress(json.dumps(payload,allow_nan=False).encode(), compresslevel=3, mtime=0))
            part.replace(out)
        data = json.loads(gzip.decompress(out.read_bytes()))
        assert (data["model"], data["design"], data["domain"], data["group"]) == (m,lock,domain,g)
        assert [c["path"] for c in data["clips"]] == [c["path"] for c in clips]
        outputs[out.name] = sha(out)
        print(m, domain, g, len(outputs), "of", len(groups), flush=True)
    save(root / "complete.json", dict(model=m, design=lock, groups=outputs,
        device=torch.cuda.get_device_name(), physical=os.environ["CUDA_VISIBLE_DEVICES"],
        peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__ == "__main__":
    main(sys.argv[1])
