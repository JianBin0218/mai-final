"""Fit the original language-model writer at the exposure of the four-slot selector.

Only frozen acoustic prefixes are cached. A batch holds 24 questions sampled as
in screen.fit. Accumulation over smaller chunks changes no optimizer boundary.
The development step scores the diagonal only. No evaluation audio is available
through this program's input functions.
"""
import gc
import os
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache
from worker import check_guard,load_model
from train import initial_state,state_hash,run
from budget_audio import features, SHAPE
from budget_design import (K,WORK,OUT,CORPORA,SEEDS,PILOT,EQUAL,COUNT,BATCH,STEPS,STOPS,
                           schedule_check,inputs,screen,jobs,path,dev_rate,check_snapshot,
                           read,sha,freeze,write_scores)
from four import examples
from reader import prompts


def design(seed,device,n=6):
    # The Four construction consumes only CPU RNG. Fixed and Cued sample the
    # layouts and subsequent permutations on CUDA, independently of CPU draws.
    torch.manual_seed(seed)
    initial=torch.randint(2,(COUNT,),device=device)
    rows=[]
    for ep in range(n):
        idx=torch.randperm(COUNT,device=device)
        orders=(initial[idx]+ep)%2
        rows.append(torch.stack((idx,orders),1).view(STEPS,BATCH,2))
    table=torch.stack(rows).cpu().numpy().astype(np.int16)
    schedule_check(table,n)
    return table


def write(x,acoustics,stems):
    """Batched x.write, allowing different equal-length audio prefixes."""
    with torch.no_grad():
        head=x.template(None)[0]
        z=torch.cat((head[None].expand(len(stems),-1,-1),acoustics),dim=1)
        cache=x.m.lm.model(inputs_embeds=z,use_cache=True).past_key_values
        if isinstance(cache,tuple):
            cache=DynamicCache.from_legacy_cache(cache)
    suffix=[torch.cat((x.template(t)[1],x.w.tokens.to(x.dtype))) for t in stems]
    h=x.m.lm.model(inputs_embeds=pad_sequence(suffix,batch_first=True),
                   past_key_values=cache,use_cache=True).last_hidden_state
    keep=torch.stack([h[i,len(v)-4:len(v)] for i,v in enumerate(suffix)])
    return keep.float()*x.w.scale+x.w.bias


@torch.no_grad()
def diagonal(x,dev,batch):
    features,stems=dev
    results=[]
    for start in range(0,len(stems),batch):
        questions=stems[start:start+batch]
        idx=torch.arange(start,start+len(questions))//4
        h=write(x,features[idx].to(x.device),questions)
        scores=x.read(h.repeat_interleave(2,0),prompts(questions))
        results.append(scores.view(-1,2,2).cpu().numpy())
    return np.concatenate(results).reshape(128,4,2,2)


def resume_checkpoint(file,record):
    tmp=file.with_suffix(".part")
    torch.save(record,tmp)
    tmp.replace(file)


def state(x):
    return {k:v.detach().cpu().clone() for k,v in x.w.state_dict().items()}


def initialize(x,m,orig,train,seed,std):
    by_path={c["path"]:i for i,c in enumerate(train)}
    x.audio=lambda p:orig[by_path[p]].to(x.device)
    init=initial_state(x,train,seed,std)
    fingerprint=state_hash(x)
    x.prefix.cache_clear()
    ref=read(K/f"coupling/{m}/fit/{seed}/matched.json")["initial"]
    assert ref["bias"]==fingerprint["bias"] and ref["tokens"]==fingerprint["tokens"]
    print("reset",m,seed,"initial scale matches historical hardware",fingerprint["scale"]==ref["scale"],flush=True)
    return init,fingerprint


@torch.no_grad()
def parity(x,features,train):
    """Check native and vectorized writer and reader before the first update."""
    rows=train[:2]
    indices=[0,0,0,0,1,1,1,1]
    qs=[r["stem"] for c in rows for r in c["questions"]]
    prefix=x.template(None)[0]
    assert all(torch.equal(prefix,x.template(q)[0]) for q in qs)
    old=torch.cat([x.write(row["path"],qs[4*j:4*j+4]) for j,row in enumerate(rows)])
    x.prefix.cache_clear()
    new=write(x,features[indices].to(x.device),qs)
    a=x.read(old.repeat_interleave(2,0),prompts(qs))
    b=x.read(new.repeat_interleave(2,0),prompts(qs))
    rms=float((new-old).norm()/old.norm())
    err=float((b-a).abs().max())
    diff=int((a.argmax(-1)!=b.argmax(-1)).sum())
    print("vectorized reference relative state error",rms,"max logit error",err,
          "prediction changes",diff,"/16",flush=True)
    assert rms<.12 and err<1.5
    return dict(state_relative=rms,max_logit=err,changed=diff,calls=16)


def update(x,opt,audio,seq,stems,truth,micro):
    opt.zero_grad(set_to_none=True)
    totals=torch.zeros(2,device=x.device)
    for start in range(0,BATCH,micro):
        idx,orders=seq[start:start+micro].astype(np.int64).T
        labels=np.where(truth[idx],orders,1-orders)
        y=torch.tensor(labels,device=x.device)
        q=[stems[j] for j in idx]
        text=[t+run.SUFFIX[int(j)] for t,j in zip(q,orders)]
        states=write(x,audio[torch.from_numpy(idx//4)].to(x.device),q)
        logits=x.read(states,text)
        loss=F.cross_entropy(logits,y,reduction="sum")/BATCH
        loss.backward()
        totals[0]+=loss.detach()
        totals[1]+=(logits.argmax(1)==y).sum()
        del states,logits,loss
    norm=torch.nn.utils.clip_grad_norm_(x.w.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return [*totals.tolist(),float(norm)]


def fit(x,m,corpus,seed,stops,audio,dev,std,reference,proof,micro):
    dest=path(m,corpus,seed,max(stops))
    if dest.with_suffix(".json").is_file():
        for epoch in stops:
            check_snapshot(m,corpus,seed,epoch,proof)
        print("verified",dest,flush=True)
        return
    t0=time.monotonic()
    train=read(K/"coupling/training.json")
    labels=examples("train")
    stems=sum(labels[0],[])*7
    truth=np.tile(labels[1].astype(bool).ravel(),7)
    assert len(audio)==1344 and len(stems)==len(truth)==COUNT
    _,init=initialize(x,m,audio[:192],train,seed,std)
    if seed==PILOT and corpus==CORPORA[0] and not reference.exists():
        freeze(reference,parity(x,audio,train))
    schedule=design(seed,x.device)
    sch=OUT/m/f"order-{seed}.npz"
    if sch.exists() and sch.with_suffix(".json").exists():
        with np.load(sch,allow_pickle=False) as file:
            assert np.array_equal(schedule,file["sequence"])
        assert sha(sch)==read(sch.with_suffix(".json"))["scores"]
    else:
        write_scores(sch,dict(sequence=schedule),dict(seed=seed,steps=STEPS))
    meta=dict(input=proof,model=m,seed=seed,corpus=corpus,initial=init,order=sha(sch))
    opt=torch.optim.AdamW(x.w.parameters(),lr=.001,weight_decay=0.)
    ck=WORK/m/f"progress-{corpus}-{seed}.pt"
    trace=[]
    devices=[]
    elapsed=0.
    if ck.is_file():
        restore=torch.load(ck,weights_only=True,map_location="cpu")
        assert restore["identity"]==meta
        x.w.load_state_dict(restore["weights"])
        opt.load_state_dict(restore["optimizer"])
        trace=restore["trace"]
        devices=restore["devices"]
        elapsed=restore["elapsed"]
        assert len(trace)%STEPS!=0 or (len(trace)//STEPS not in stops or
                    path(m,corpus,seed,len(trace)//STEPS).with_suffix(".json").exists())
        print("resuming",m,corpus,seed,len(trace),flush=True)
    devices.append(dict(first_update=len(trace)+1,device=torch.cuda.get_device_name(),micro=micro,
                        torch=str(torch.__version__)))
    print("begin",m,corpus,seed,stops,flush=True)
    for j in range(len(trace),max(stops)*STEPS):
        ep=j//STEPS+1
        trace.append(update(x,opt,audio,schedule[ep-1,j%STEPS],stems,truth,micro))
        count=j+1
        if count in (1,4,12) or count%32==0:
            print(m,corpus,seed,"update",count,"/",max(stops)*STEPS,
                  "CE",round(np.mean([z[0] for z in trace[-32:]]),5),"s",round(elapsed+time.monotonic()-t0,1),
                  "peak MiB",torch.cuda.max_memory_allocated()//2**20,flush=True)
        if count%STEPS==0 and ep in stops:
            scores=diagonal(x,dev,micro)
            result=path(m,corpus,seed,ep)
            row=dict(**meta,epoch=ep,updates=count,questions=count*BATCH,M=dev_rate(scores),
                     devices=list(devices),elapsed=round(elapsed+time.monotonic()-t0,2),
                     peak_MiB=torch.cuda.max_memory_allocated()//2**20,
                     train_ce=float(np.mean([r[0] for r in trace[-STEPS:]])),
                     train_accuracy=float(sum(r[1] for r in trace[-STEPS:])*100/COUNT))
            if not result.with_suffix(".json").is_file():
                write_scores(result,dict(dev=scores,**{k:v.numpy() for k,v in state(x).items()}),row)
            check_snapshot(m,corpus,seed,ep,proof)
            print("development",m,seed,corpus,ep,row["M"],"elapsed",row["elapsed"],flush=True)
        if count%32==0:
            resume_checkpoint(ck,dict(identity=meta,weights=state(x),optimizer=opt.state_dict(),trace=trace,
                                 devices=devices,elapsed=elapsed+time.monotonic()-t0))
    x.w.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()


def run_model(m,stage):
    check_guard()
    assert stage in ("pilot","replicate","all")
    hp=inputs(m)
    (OUT/m).mkdir(parents=True,exist_ok=True)
    x=load_model(m)
    x.w.requires_grad_(True)
    assert set(dict(x.w.named_parameters()))=={"tokens","scale","bias"}
    assert sum(v.numel() for v in x.w.parameters())==6*SHAPE[m][1]
    std=x.m.embed.weight.detach().float().std().item()
    micro=int(os.environ.get("BUDGET_MICRO","8" if m=="qwen" else "12"))
    assert BATCH%micro==0
    dv=features(m,"dev"),sum(examples("dev")[0],[])
    ref=OUT/m/"vectorization.json"
    if stage in ("pilot","all"):
        for c in CORPORA:
            fit(x,m,c,PILOT,STOPS,features(m,c),dv,std,ref,hp,micro)
        freeze(OUT/f"{m}-choice.json",screen(m))
    if stage in ("replicate","all"):
        result=screen(m)
        assert read(OUT/f"{m}-choice.json")==result
        last=None
        for c,seed,stops in sorted(jobs(m,result)):
            if last!=c:
                raw=features(m,c)
                last=c
            fit(x,m,c,seed,stops,raw,dv,std,ref,hp,micro)


if __name__=="__main__":
    run_model(sys.argv[1],sys.argv[2])
