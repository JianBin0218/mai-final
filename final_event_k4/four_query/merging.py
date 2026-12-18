"""Equal-length, training-free controls based on Luo et al., arXiv:2605.25179, Eqs. 2–6.

This is an independent implementation at a more severe length limit than their experiments.
Only pre-projector activations of the valid frames enter the merger. For MiDashengLM this is
the input to the projector MLP after its grouping of five consecutive encoder frames.
Each round averages current tokens with equal weight within each destination, keeps all
unmatched sources, and returns them in the temporal order of surviving indices. Indices
within the two parity lists set the local window. Stable ties favor the earlier index.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from width_replay import A,OUT,K,HERE,SEEDS,MODELS,T,WIDTH,sha,read,clips,baselines
from cohorts import BUILD,get_scores,write_scores
from rates import columns,summarize,B,GROUP_SEED,FIT_SEED
from integrity import check_logits

METHODS = ("mean","local","global")
SETS = ("fresh","transfer")
WINDOW = 8
DEST = OUT/"merging"


def step(x,keep=4,window=WINDOW):
    n = len(x)
    assert 1<=keep<n
    a,b = x[::2],x[1::2]
    unit = x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12)
    score = unit[::2] @ unit[1::2].T
    i,j = np.arange(len(a)),np.arange(len(b))
    if window is not None:
        score[np.abs(i[:,None]-j)>window] = -np.inf
    dest = score.argmax(1)
    best = score[i,dest]
    assert np.isfinite(best).all()
    chosen = np.argsort(-best,kind="stable")[:min(n-keep,len(a))]
    groups = dest[chosen]
    z = x.copy()
    out = z[1::2]
    np.add.at(out,groups,a[chosen])
    out /= (1+np.bincount(groups,minlength=len(b)))[:,None]
    retain = np.ones(n,bool)
    retain[chosen*2] = False
    return z[retain]


def merge(x,kind,keep=4):
    assert kind in METHODS and x.ndim==2 and len(x)>=keep
    if kind=="mean":
        return np.stack([x[i*len(x)//keep:(i+1)*len(x)//keep].mean(0) for i in range(keep)])
    while len(x)>keep:
        x = step(x,keep,WINDOW if kind=="local" else None)
    return x


def identity(m,split,items):
    return dict(model=m,split=split,methods=list(METHODS),window=WINDOW,
                site="multi_modal_projector" if m=="qwen" else "audio_projector.net",
                revision=read(K/"coupling/fit_design.json")["revisions"][m],
                writers=[sha(OUT/f"writers/{m}-{s}.npz") for s in SEEDS],seeds=list(SEEDS),
                target="frame" if split=="fresh" else "full_width",
                bank=sha(A/m/"frame_pca.npz"),waves=[c["wave"] for c in items],
                n=len(items),bytes=8*WIDTH[m],frames=T[m])


def files(root,proof,spec):
    assert proof["identity"]==spec and set(proof["files"])==set(METHODS)|set(map(str,SEEDS))
    for k,v in proof["files"].items():
        path = root/(k+".bin")
        assert sha(path)==v and path.stat().st_size==spec["n"]*spec["bytes"]
        yield k,np.fromfile(path,dtype="u1").reshape(spec["n"],spec["bytes"])


def write(x,m,split):
    import torch
    from codec import arrays
    from memory import write_record
    from full_width import FullWidthWriter,compile_width
    from sources import save
    items = clips(split)
    spec = identity(m,split,items)
    root = BUILD/"merging"/m/split
    root.mkdir(exist_ok=True,parents=True)
    check = root/"written.json"
    if check.exists():
        assert sum(1 for _ in files(root,read(check),spec))==len(METHODS)+len(SEEDS)
        return
    bank = arrays(A/m/"frame_pca.npz")
    if split=="fresh":
        device_bank = {k:v.to(x.device) for k,v in bank.items()}
        from fixed import encode
    weights = {str(s):arrays(OUT/f"writers/{m}-{s}.npz") for s in SEEDS}
    writers = {k:FullWidthWriter(m,compile_width(m,bank,v)) for k,v in weights.items()}
    buffers = {k:bytearray() for k in (*METHODS,*writers)}
    projector = x.m.base.multi_modal_projector if m=="qwen" else x.base.audio_projector.net
    features = hashlib.sha256()
    with torch.no_grad():
        for i,c in enumerate(items):
            assert sha(Path(c["path"]))==c["wave"]
            observed = []
            hook = projector.register_forward_hook(lambda layer,args,out:observed.append((args[0],out)))
            try:
                raw = x.audio(c["path"])
            finally:
                hook.remove()
                x.audio.cache_clear()
            assert raw.shape==(T[m],WIDTH[m]) and raw.dtype==torch.bfloat16 and len(observed)==1
            before,after = observed.pop()
            assert before.ndim==3 and before.shape[0]==1 and torch.equal(after[0,:len(raw)],raw)
            a = before[0,:len(raw)].float().cpu().contiguous().numpy()
            assert np.isfinite(a).all()
            features.update(a)
            for method in METHODS:
                z = torch.from_numpy(merge(a,method)).to(device=x.device,dtype=before.dtype)
                v = projector(z[None])[0].contiguous()
                assert v.dtype==torch.bfloat16 and v.shape==(4,WIDTH[m]) and v.isfinite().all()
                buffers[method].extend(v.view(torch.uint8).cpu().numpy().tobytes())
            if split=="fresh":
                packet = write_record(raw,device_bank)[None].cpu()
                for key,p in weights.items():
                    buffers[key].extend(encode(m,packet,bank,p)[0].numpy().tobytes())
            else:
                acoustic = raw.cpu()
                for key,writer in writers.items():
                    buffers[key].extend(writer.ingest(acoustic))
            if i==0 or (i+1)%80==0:
                print(m,split,"merge controls",i+1,"width",a.shape[1],flush=True)
    outputs = {}
    for k,data in buffers.items():
        path = root/(k+".bin")
        path.write_bytes(data)
        outputs[k] = sha(path)
    result = dict(identity=spec,files=outputs,feature_width=a.shape[1],features=features.hexdigest(),
                  device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    assert sum(1 for _ in files(root,result,spec))==len(buffers)
    save(check,result)


def ask(x,m,split):
    import torch
    from trials import index
    from four import Direct,encode_stems,no_reread
    from read_fixed import score
    x.audio = x.prefix = no_reread
    items = clips(split)
    spec = identity(m,split,items)
    root = BUILD/"merging"/m/split
    proof = read(root/"written.json")
    target = DEST/f"{m}-{split}.npz"
    if target.exists() and target.with_suffix(".json").exists():
        _,p = get_scores(target)
        assert p["ingestion"]==proof and proof["identity"]==spec
        return
    stems = [c["stems"] for c in items]
    vocab = index(stems)
    ids = encode_stems(vocab,stems,x.device)
    readers = {timed:Direct(x,vocab,T[m],timed) for timed in (True,False)}
    values,trained = {},{}
    for k,data in files(root,proof,spec):
        result = score(readers[True],m,data,ids).reshape(-1,4,4,2,2)
        if k in METHODS:
            values[k] = result[:,None]
            a = score(readers[False],m,data,ids).reshape(-1,4,4,2,2)
            values[k+"_dense"] = a[:,None]
        else:
            trained[int(k)] = result
    values["fixed"] = np.stack([trained[s] for s in SEEDS],axis=1)
    write_scores(target,values,dict(ingestion=proof,device=torch.cuda.get_device_name(),
                                    torch=str(torch.__version__),calls_per_request=1))
    print(m,split,"matched projections scored",flush=True)


def evaluate(m,split):
    items = clips(split)
    spec = identity(m,split,items)
    data,meta = get_scores(DEST/f"{m}-{split}.npz")
    proof = meta["ingestion"]
    assert proof["identity"]==spec and meta["calls_per_request"]==1
    assert set(proof["files"])==set(METHODS)|set(map(str,SEEDS))
    assert all(len(v)==64 for v in proof["files"].values()) and proof["feature_width"]>0
    assert len(proof["features"])==64
    assert set(data)=={"fixed"}|{k+suffix for k in METHODS for suffix in ("","_dense")}
    for k,v in data.items():
        assert v.shape==(len(items)//4,len(SEEDS) if k=="fixed" else 1,4,4,2,2)
    ref,_ = baselines(m,split,items)
    original = ref["archived"] if split=="fresh" else get_scores(OUT/f"width/{m}-transfer.npz")[0]["full_width"]
    flips = int(((data["fixed"][...,1]>data["fixed"][...,0])!=(original[...,1]>original[...,0])).sum())
    metrics = columns(check_logits(dict(matched=ref["matched"],**data)))
    stats = summarize(metrics)
    print(m,split,*(f"{k} {v[0]:.2f}" for k,v in stats["source"].items()
                   if k=="P" or k.endswith("_P") and not k.startswith(("matched","delta"))),
          "different from original",flips,flush=True)
    return dict(estimates=stats,site=spec["site"],width=proof["feature_width"],changed=flips,choices=original.size//2)


if __name__=="__main__":
    assert __debug__
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    result = dict(models={m:{k:evaluate(m,k) for k in SETS} for m in MODELS},
                  draws=B,group_seed=GROUP_SEED,fit_seed=FIT_SEED,window=WINDOW)
    if args.out:
        args.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    else:
        assert result==read(HERE/"merging.json")
        print("Verified the training-free comparisons")
