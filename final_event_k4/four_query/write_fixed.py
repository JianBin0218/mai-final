"""Question-free CPU conversion to fixed-width four-vector records. Write no label or text."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
from fixed import D,T,R,encode,decode,compile_parameters

K = Path("final_event_k4")
A = K/"reuse"
HERE = K/"four_query"
BUILD = HERE/"build"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def records(m, split):
    if split=="dev":
        root = BUILD/m
        assert sha(root/"dev.npy")==read(root/"packets.json")["dev"]["sha256"]
        return np.load(root/"dev.npy",allow_pickle=False)
    if split=="fresh":
        root = BUILD/"fresh"/m
        assert sha(root/"q4.npy")==read(root/"encoding.json")["q4"]
        return np.load(root/"q4.npy",allow_pickle=False)
    n = {"familiar":80,"unseen":64}[split]
    archive = read(A/m/"encode/complete.json")["records"]
    frames = []
    for j in range(n):
        file = K/"cache/reuse/records"/m/f"{split}-{j:02}.npz"
        assert sha(file)==archive[file.name]
        with np.load(file,allow_pickle=False) as z:
            frames.append(z["q4"][::2].copy())
    return np.concatenate(frames)


def writer(model,name,ep,bank):
    folder = BUILD/model/name/"blind"
    job = read(folder/"trace.json")
    assert job["blind"] and job["settings"]["locality"]==4 and not job["settings"]["dense"]
    row = next(r for r in job["records"] if r["epoch"]==ep)
    path = folder/f"ep{ep:02}.pt"
    assert sha(path)==row["checkpoint"]
    state = torch.load(path, map_location="cpu",weights_only=True)
    params = compile_parameters(model,state,bank)
    return params,row["checkpoint"]


@torch.no_grad()
def write(model,name,ep,split,arms=("fixed",)):
    src = A/model/"frame_pca.npz"
    with np.load(src,allow_pickle=False) as z:
        bank = {k:torch.from_numpy(v) for k,v in z.items()}
    params,stamp = writer(model,name,ep,bank)
    pack = records(model,split)
    assert pack.dtype==np.uint8 and pack.shape==(len(pack),8*D[model])
    inputs = torch.from_numpy(pack)
    root = BUILD/model/name/"blind"/f"files{ep:02}"
    root.mkdir(exist_ok=True,parents=True)
    weights = root/"compiled.npz"
    np.savez(weights,**{k:v.numpy() for k,v in params.items()})
    proof = dict(model=model,run=name,epoch=ep,source=hashlib.sha256(pack.tobytes()).hexdigest(),
                 split=split,examples=len(pack),bytes=8*D[model],frames=T[model],rank=R[model],
                 encoder_weights=sum(v.numel() for v in params.values()),checkpoint=stamp,
                 shared=sha(weights),bank=sha(src),outputs={})
    for key in arms:
        out = root/f"{split}-{key}.bin"
        tmp = out.with_suffix(".part")
        spans = []
        start = time.perf_counter()
        with tmp.open("wb") as stream:
            for frame in inputs.split(16):
                data,w = encode(model,frame,bank,params,None if key=="fixed" else key)
                stream.write(data.numpy().tobytes())
                spans.append(1/w.square().sum(-1))
        dt = time.perf_counter()-start
        assert tmp.stat().st_size==8*D[model]*len(pack)
        tmp.replace(out)
        on_disk = np.fromfile(out,dtype="u1").reshape(len(pack),-1)
        slots = decode(model,torch.from_numpy(on_disk))
        assert slots.shape==(len(pack),4,D[model]) and slots.isfinite().all()
        assert torch.equal(slots.view(torch.uint8).view_as(inputs),torch.from_numpy(on_disk))
        proof["outputs"][key] = dict(sha=sha(out),virtual_frames=torch.cat(spans).mean(0).tolist(),
                                     actual_bytes=out.stat().st_size)
        print(model,name,ep,split,key,len(pack),out.stat().st_size,"bytes",round(dt,3),"seconds",
              "mean effective frames",np.round(proof["outputs"][key]["virtual_frames"],2),flush=True)
    save(root/f"{split}.json",proof)
    return proof


if __name__=="__main__":
    assert os.sched_getaffinity(0)<=set(range(4)) and __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=D)
    p.add_argument("name")
    p.add_argument("epoch",type=int)
    p.add_argument("split",choices=("dev","familiar","unseen","fresh"))
    p.add_argument("--ablations",action="store_true")
    args = p.parse_args()
    modes = ("fixed","uniform","identity","prior") if args.ablations else ("fixed",)
    write(args.model,args.name,args.epoch,args.split,modes)
