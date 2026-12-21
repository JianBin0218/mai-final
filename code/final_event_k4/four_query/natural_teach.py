"""Frozen full-audio targets on 472 training recordings. Never import the evaluation manifest."""
import argparse
import time
from pathlib import Path
import numpy as np

from cohorts import HERE, K, BUILD, get_scores, read, sha, write_scores

OUT = HERE / "evidence/natural"
CACHE = BUILD / "natural"
SOURCE = OUT / "support.json"
SUPPORT = "5345623d3d2a36b2c4e97aa46d0623fee8868cb126323a81a73cb953d1612966"


def examples():
    assert sha(SOURCE) == SUPPORT
    rows = read(SOURCE)["rows"]
    assert len(rows) == 472
    keys = [r["key"] for r in rows]
    assert keys == [f"s{i:03}" for i in range(len(rows))]
    for r in rows:
        assert set(r) == {"key", "wave", "path", "stems", "other"}
        assert Path(r["path"]) == CACHE / "audio" / (r["key"]+".wav")
        assert len(set(r["stems"])) == 4
    swap = np.array([keys.index(c["other"]) for c in rows])
    assert (swap != np.arange(len(rows))).all() and np.array_equal(swap[swap],np.arange(len(rows)))
    return rows, swap


def identity(m):
    files = [Path(__file__), K/"reuse/crowd_score.py", K/"reuse/reader.py", K/"reuse/worker.py", K/"run.py"]
    return dict(model=m, revision=read(K/"coupling/fit_design.json")["revisions"][m],
                scripts={p.name:sha(p) for p in files}, support=SUPPORT,
                axes=["question_owner", "audio_own_then_exchange", "stem", "layout", "logit"])


def teacher(m, *, check_cache=False):
    rows, swap = examples()
    data, proof = get_scores(OUT / f"{m}-teacher.npz")
    assert proof["identity"] == identity(m)
    assert set(data) == {"logits"} and data["logits"].shape == (len(rows),2,4,2,2)
    assert data["logits"].dtype == np.float32 and np.isfinite(data["logits"]).all()
    assert np.array_equal(proof["swap"],swap)
    assert len(proof["frames"]) == len(proof["features"]) == len(rows)
    if check_cache:
        root = CACHE/m/"support"
        assert proof["features"] == [sha(root/(r["key"]+".bf16")) for r in rows]
    return rows, swap, data["logits"], proof


def make(x, m):
    import torch
    from crowd_score import direct
    from fixed import D
    rows, swap = examples()
    folder = CACHE / m / "support"
    folder.mkdir(exist_ok=True, parents=True)
    file = OUT / f"{m}-teacher.npz"
    if file.exists() and file.with_suffix(".json").is_file():
        teacher(m,check_cache=True)
        return
    source = identity(m)
    results, lengths, sigs, devices = [], [], [], []
    begin = time.perf_counter()
    with torch.no_grad():
        for i, r in enumerate(rows):
            key = r["key"]
            path = folder / (key + ".bf16")
            piece = folder / (key + ".npz")
            assert sha(Path(r["path"])) == r["wave"]
            if piece.exists() and piece.with_suffix(".json").exists():
                v, meta = get_scores(piece)
                assert meta["identity"] == source and meta["key"] == key and sha(path) == meta["feature"]
            else:
                raw = x.audio(r["path"])
                x.audio.cache_clear()
                assert raw.dtype == torch.bfloat16 and raw.size(1) == D[m] and raw.isfinite().all()
                path.write_bytes(raw.cpu().contiguous().view(torch.uint8).numpy().tobytes())
                # Each stem is asked once of its own file and once of its partner,
                # in both orders. Exactly the native reference implementation.
                outcomes = torch.stack([direct(x,raw,rows[j]["stems"]) for j in (i, swap[i])])
                v = dict(scores=outcomes.cpu().numpy())
                meta = write_scores(piece,v,dict(identity=source,key=key,feature=sha(path),
                                    frames=len(raw),device=torch.cuda.get_device_name(),
                                    torch=str(torch.__version__)))
                del raw, outcomes
                x.template.cache_clear()
                if i == 0 or (i+1)%20 == 0 or i+1 == len(rows):
                    print(m, "teacher", i+1, "/", len(rows), round(time.perf_counter()-begin,1),
                          "s, peak MiB", torch.cuda.max_memory_allocated()//2**20, flush=True)
            assert v["scores"].shape == (2,4,2,2) and path.stat().st_size == 2*meta["frames"]*D[m]
            results.append(v["scores"])
            lengths.append(meta["frames"])
            sigs.append(meta["feature"])
            devices.append((meta["device"],meta["torch"]))
    per_audio = np.stack(results)
    # Convert from audio owner to question owner. The exchange map is an involution.
    logits = np.stack([per_audio[:,0],per_audio[swap,1]],axis=1)
    assert np.array_equal(logits[swap,1],per_audio[:,1])
    write_scores(file,dict(logits=logits),dict(identity=source,swap=swap.tolist(),
                 frames=lengths,features=sigs,devices=[list(r) for r in sorted(set(devices))]))
    teacher(m,check_cache=True)
    print(m,"full-audio teacher requests",logits.size//2,"sha",sha(file),flush=True)


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=("qwen","dasheng"))
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    if args.check:
        teacher(args.model)
    else:
        from worker import check_guard, load_model
        check_guard()
        make(load_model(args.model),args.model)
