"""Audio-only writing with the original Matched+ schedule. Use launch.py."""
import gc
from hashlib import sha256
import sys
from time import monotonic
import numpy as np
import torch
from torch.nn import functional as F

from mix_fit import (check_guard, load_model, features, examples, device, restore, state_hash, run,
                     state, write, resume_checkpoint, write_scores, SHAPE)
from mix_blind import (LOCAL, SEEDS, N, BATCH, verify, spec, params, check_fit, get_scores, initial,
                       order, digest)


def update(x,opt,audio,batch,stems,truth):
    opt.zero_grad(set_to_none=True)
    j,layout=batch.astype(np.int64).T
    targets=torch.tensor(np.where(truth[j],layout,1-layout),device=x.device)
    prompts=[stems[t]+run.SUFFIX[int(o)] for t,o in zip(j,layout)]
    # Only this input to the original writer changes. Use the existing
    # audio-only chat template. There is no question or answer segment.
    z=write(x,audio[torch.from_numpy(j//4)].to(x.device),[None]*BATCH)
    logits=x.read(z,prompts)
    loss=F.cross_entropy(logits,targets,reduction="sum")/BATCH
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(x.w.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return [loss.item(),int((logits.argmax(1)==targets).sum()),float(norm)]


def fit(x,m,s,key,audio,stems,truth):
    dest=params(m,s,"blind")
    if dest.with_suffix(".json").is_file():
        check_fit(m,s,key)
        return
    claim=spec(m,s,key)
    init=get_scores(initial(m,s))[0]
    restore(x,init)
    assert state_hash(x)==claim["initial"]
    torch.manual_seed(s)
    batches=order(m,s).reshape(N,BATCH,2)
    assert digest(batches)==claim["schedule"]
    opt=torch.optim.AdamW(x.w.parameters(),lr=.001,weight_decay=0.)
    start=monotonic()
    progress=LOCAL/m/f"resume-{s}.pt"
    progress.parent.mkdir(exist_ok=True,parents=True)
    trace=[]
    devices=[]
    elapsed=0.
    if progress.exists():
        a=torch.load(progress,map_location="cpu",weights_only=True)
        assert a["input"]==claim
        trace,devices,elapsed=a["trace"],a["devices"],a["elapsed"]
        x.w.load_state_dict(a["weights"])
        opt.load_state_dict(a["optimizer"])
        torch.set_rng_state(a["cpu"])
        torch.cuda.set_rng_state(a["cuda"])
    if len(trace)<N:
        hardware=device()
        hardware["device_sha256"]=sha256(hardware.pop("uuid").encode("ascii")).hexdigest()
        devices.append(dict(first=len(trace)+1,**hardware))
    for idx in range(len(trace),N):
        trace.append(update(x,opt,audio,batches[idx],stems,truth))
        if len(trace) in (1,4,12) or len(trace)%32==0:
            print(m,"blind",s,len(trace),"/",N,"seconds",round(elapsed+monotonic()-start,1),
                  "recent CE",round(float(np.mean([r[0] for r in trace[-32:]])),5),flush=True)
        if len(trace)%16==0:
            resume_checkpoint(progress,dict(input=claim,trace=trace,devices=devices,weights=state(x),
                optimizer=opt.state_dict(),elapsed=elapsed+monotonic()-start,
                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))
    x.w.zero_grad(set_to_none=True)
    data={k:v.numpy() for k,v in state(x).items()}
    proof=dict(input=claim,updates=len(trace),questions=BATCH*len(trace),trace=trace,
               devices=devices,train_seconds=elapsed+monotonic()-start,
               peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    write_scores(dest,data,proof)
    info=check_fit(m,s,key)
    print("verified",m,"blind",s,info["scores"],round(info["train_seconds"],1),flush=True)
    gc.collect()
    torch.cuda.empty_cache()


def main(m):
    check_guard()
    key=verify()
    for s in SEEDS:
        if params(m,s,"blind").with_suffix(".json").is_file():
            check_fit(m,s,key)
    if all(params(m,s,"blind").with_suffix(".json").is_file() for s in SEEDS):
        return
    x=load_model(m)
    x.w.requires_grad_(True)
    assert sum(p.numel() for p in x.w.parameters())==6*SHAPE[m][1]
    audio=features(m,"varied")
    qs,bits=examples("train")
    stems=sum(qs,[])*7
    truth=np.tile(bits.astype(bool).ravel(),7)
    assert len(audio)==1344 and len(stems)==len(truth)==N*BATCH//2
    for s in SEEDS:
        fit(x,m,s,key,audio,stems,truth)


if __name__=="__main__":
    main(*sys.argv[1:])
