"""Time CPU conversion from resident encoder outputs to one memory on the earlier development files."""
import argparse
from pathlib import Path
import hashlib
import os
import random
import time
import numpy as np
from cohorts import K,HERE,read,sha
from sources import save
from integrity import WIDTH,T
from selection import MODELS

RNG = 2026121912
METHODS = ("fixed","full_width")
OUT = HERE/"evidence"


def schedule():
    rng = random.Random(RNG)
    for i in range(128):
        for repeat in range(3):
            order = list(METHODS)
            rng.shuffle(order)
            yield i,repeat,order


def audit(m):
    v = read(OUT/f"{m}-ingest.json")
    assert v["writer"]==sha(OUT/f"writers/{m}-17.npz") and v["bank"]==sha(K/f"reuse/{m}/frame_pca.npz")
    assert v["threads"]==1 and v["model"]==m and v["inputs"]==128
    assert v["seed"]==RNG and len(v["trials"])==384
    for row,(i,n,order) in zip(v["trials"],schedule(),strict=True):
        assert row["i"]==i and row["repeat"]==n and row["order"]==order
        assert all(np.isfinite(row["ms"][key]) and row["ms"][key]>0 for key in METHODS)
    assert all(v["payload"][k]==8*WIDTH[m]*128 and len(v["sha256"][k])==64 for k in METHODS)
    times = {k:np.asarray([r["ms"][k] for r in v["trials"]]).reshape(128,3) for k in METHODS}
    medians = {k:np.median(t,axis=1) for k,t in times.items()}
    medians["ratio"] = medians["fixed"]/medians["full_width"]
    return dict(cpu=v["cpu"],threads=v["threads"],quartiles={k:np.percentile(t,[25,50,75]).tolist()
                                                            for k,t in medians.items()})


def measure(m):
    import torch
    from codec import Writer,arrays,slots
    from full_width import FullWidthWriter,compile_width
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    root = K/f"cache/reuse/features/{m}/dev"
    manifest = read(root/"complete.json")["records"]
    examples = []
    for i in range(128):
        p = root/f"{i}.pt"
        assert sha(p)==manifest[str(i)]["sha256"]
        a = torch.load(p,map_location="cpu",weights_only=True)
        assert a.dtype==torch.bfloat16 and a.shape==(T[m],WIDTH[m]) and a.isfinite().all()
        examples.append(a)
    fp = OUT/f"writers/{m}-17.npz"
    bp = K/f"reuse/{m}/frame_pca.npz"
    methods = dict(fixed=Writer(m),full_width=FullWidthWriter(m,compile_width(m,arrays(bp),arrays(fp))))
    # The ordinary API starts with the BF16 encoder output, and returns a complete byte string.
    for a in examples[:8]:
        for writer in methods.values():
            slots(m,writer.ingest(a))
    hashes = {k:hashlib.sha256() for k in METHODS}
    size = {k:0 for k in METHODS}
    trials = []
    for i,n,order in schedule():
        if n==0:
            saved = {}
        clip = examples[i]
        elapsed = {}
        for key in order:
            invoke = methods[key].ingest
            start = time.perf_counter_ns()
            value = invoke(clip)
            elapsed[key] = (time.perf_counter_ns()-start)/1.e6
            if n==0:
                hashes[key].update(value)
                size[key] += len(value)
                saved[key] = value
            else:
                assert saved[key]==value
        trials.append(dict(i=i,repeat=n,order=order,ms=elapsed))
    cpu = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    result = dict(model=m,inputs=len(examples),threads=torch.get_num_threads(),cpu=cpu,
                  seed=RNG,torch=str(torch.__version__),writer=sha(fp),bank=sha(bp),
                  sha256={k:v.hexdigest() for k,v in hashes.items()},payload=size,trials=trials)
    save(OUT/f"{m}-ingest.json",result)
    print(m,audit(m),flush=True)


if __name__=="__main__":
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure",action="store_true")
    args = parser.parse_args()
    for model in MODELS:
        if args.measure:
            measure(model)
        else:
            print(model,audit(model))
