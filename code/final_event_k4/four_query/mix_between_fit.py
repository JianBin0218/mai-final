"""Fit the three intermediate development points. Operate under launch.py."""
import gc
from time import monotonic
import sys
import numpy as np
import torch

from mix_fit import (update,development,restore,cache_initial,check_guard,load_model,features,device,
                     state,state_hash,resume_checkpoint,examples,Direct,encode_stems,write_scores,SHAPE)
from mix_between import (base,LOCAL,EXTRA,COUNT,SEEDS,PILOT,N,BATCH,inputs,assignment,order,initial,
                         marker,file,verify,choose,validate,get_scores,dev_summary,read,freeze)


def train(x,m,s,k,lock,audio,stems,truth,dev=None):
    dest=file(m,s,k)
    if dest.with_suffix(".json").is_file():
        validate(m,s,k,lock)
        print("checked",m,k,s,flush=True)
        return
    spec=inputs(m,s,k,lock)
    assert (s==PILOT)==(dev is not None)
    start=monotonic()
    restore(x,get_scores(initial(m,s))[0])
    assert state_hash(x)==spec["initial"]
    torch.manual_seed(s)
    batches=order(m,s).reshape(N,BATCH,2)
    a=assignment(s,k)
    optimizer=torch.optim.AdamW(x.w.parameters(),lr=.001,weight_decay=0.)
    resume=LOCAL/m/f"resume-{k}-{s}.pt"
    resume.parent.mkdir(parents=True,exist_ok=True)
    trace=[]
    devices=[]
    elapsed=0.
    if resume.is_file():
        obj=torch.load(resume,weights_only=True,map_location="cpu")
        assert obj["input"]==spec
        trace,devices,elapsed=obj["trace"],obj["devices"],obj["elapsed"]
        x.w.load_state_dict(obj["weights"])
        optimizer.load_state_dict(obj["optimizer"])
        torch.set_rng_state(obj["cpu"])
        torch.cuda.set_rng_state(obj["cuda"])
    if len(trace)<N:
        devices.append(dict(first=len(trace)+1,**device()))
    for i in range(len(trace),N):
        trace.append(update(x,optimizer,audio,batches[i],a[i//base.STEPS],stems,truth))
        if len(trace) in (1,4,12) or len(trace)%32==0:
            print(m,f"{k}/16",s,len(trace),"/",N,"seconds",round(elapsed+monotonic()-start,1),
                  "recent CE",round(float(np.mean([v[0] for v in trace[-32:]])),5),flush=True)
        if len(trace)%16==0:
            resume_checkpoint(resume,dict(input=spec,trace=trace,devices=devices,weights=state(x),
                optimizer=optimizer.state_dict(),elapsed=elapsed+monotonic()-start,
                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))
    result={key:v.numpy() for key,v in state(x).items()}
    x.w.zero_grad(set_to_none=True)
    train_seconds=elapsed+monotonic()-start
    scores={}
    if dev is not None:
        result["dev"]=development(x,dev)
        scores=dev_summary(result["dev"])
    meta=dict(input=spec,trace=trace,devices=devices,steps=N,questions=BATCH*N,dev=scores,
              train_seconds=train_seconds,seconds=elapsed+monotonic()-start,
              peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    write_scores(dest,result,meta)
    stamp=validate(m,s,k,lock)
    print("archived refinement",m,k,s,stamp["scores"],scores,round(stamp["seconds"],1),flush=True)
    gc.collect()
    torch.cuda.empty_cache()


def main(m):
    check_guard()
    lock=verify()
    assert base.choose(m,base.verify())==read(base.ROOT/f"{m}-choice.json")
    if marker(m).exists():
        chosen=choose(m,lock)
        assert read(marker(m))==chosen
        k=chosen["selected"]
        if k not in EXTRA or all(file(m,s,k).with_suffix(".json").exists() for s in SEEDS):
            print("all required outputs present",m,flush=True)
            return
    x=load_model(m)
    x.w.requires_grad_(True)
    assert sum(p.numel() for p in x.w.parameters())==6*SHAPE[m][1]
    audio=features(m,"varied")
    cache_initial(x,m,audio,base.verify())
    stems,labels=examples("train")
    stems=sum(stems,[])*7
    truth=np.tile(labels.astype(bool).ravel(),7)
    assert len(stems)==len(truth)==COUNT and len(audio)==1344
    if not marker(m).exists():
        rows=examples("dev")[0]
        vocab=sorted(set(sum(rows,[])))
        with torch.no_grad():
            dev=features(m,"dev"),rows,Direct(x,vocab,SHAPE[m][0],False),encode_stems(vocab,rows,x.device)
        for k in EXTRA:
            train(x,m,PILOT,k,lock,audio,stems,truth,dev)
        freeze(marker(m),choose(m,lock))
        del dev
    chosen=choose(m,lock)
    assert chosen==read(marker(m))
    print("development refinement frozen",m,chosen,flush=True)
    k=chosen["selected"]
    if k in EXTRA:
        for s in SEEDS[1:]:
            train(x,m,s,k,lock,audio,stems,truth)
    print("done",m,k,flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
