"""Additional fits for the reviewer-requested controls, using frozen training rules.

No test features are inputs. Every fit writes to a new directory. All model
entry points must run via launch.py. The label-only fit retains both columns of
the original training batches, with exactly zero gradient on exchanged items.
"""
from argparse import Namespace
from pathlib import Path
import gc
import sys
import time
import numpy as np
import torch

from worker import check_guard,load_model
from train import initial_state,state_hash,train_arm
from pairing import schedule,check
from budget_audio import features
from budget_design import (K,HERE,OUT,WORK,BUILD,DESIGN,PROTOCOL,SEEDS,OLD_FITS,LAB_FITS,
                           PILOT,read,sha,write_scores,get_scores,dev_rate,variant,selected)
from four import setup,sample,no_reread
# The independent study under coupling also has a replicate.py.
sys.path.insert(0,str(HERE.resolve()))
from replicate import train_inputs
from screen import fit
from fixed import compile_parameters
from full_width import compile_width,FullWidthWriter
from natural_fit import CONFIG,order
from natural_supervised import step
from natural_label import LABELS,targets
from natural_train import Update,load_support,reader_for
from codec import arrays
from selection import identify,validate
from budget_train import resume_checkpoint


def metadata(m,role,seed):
    files=["review_fits","budget_design","budget_train","screen","four","fixed","full_width",
           "natural_supervised","natural_label","natural_train","natural_fit","natural_teach"]
    inputs=[HERE/(n+".py") for n in files]+[K/"coupling/train.py",K/"coupling/pairing.py",
           K/"coupling/training.json",HERE/"evidence/natural/lock.json",LABELS,
           K/f"reuse/{m}/frame_pca.npz",OUT/f"{m}-encoder.json"]
    return dict(model=m,role=role,seed=seed,protocol=PROTOCOL,inputs={str(f):sha(f) for f in inputs})


def destination(m,role,seed):
    return OUT/m/f"{role}-{seed}.npz"


def exists(m,role,seed):
    p=destination(m,role,seed)
    if not p.with_suffix(".json").is_file():
        return False
    _,meta=get_scores(p)
    assert meta["identity"]==metadata(m,role,seed)
    print("verified",m,role,seed,flush=True)
    return True


def store(m,role,seed,params,**stats):
    p=destination(m,role,seed)
    assert not p.with_suffix(".json").is_file()
    out={k:v.detach().cpu().numpy().copy() for k,v in params.items()}
    info=write_scores(p,out,dict(identity=metadata(m,role,seed),device=torch.cuda.get_device_name(),
                         torch=str(torch.__version__),peak_MiB=torch.cuda.max_memory_allocated()//2**20,**stats))
    print("archived",m,role,seed,info["scores"],flush=True)


def old_reference(x,m):
    data=read(K/"coupling/training.json")
    ids={c["path"]:i for i,c in enumerate(data)}
    raw=features(m,"original")
    x.audio=lambda p:raw[ids[p]].to(x.device)
    std=x.m.embed.weight.detach().float().std().item()
    x.w.requires_grad_(True)
    for seed in OLD_FITS:
        if exists(m,"reference",seed):
            continue
        seq=schedule(seed,data)
        check(seq,data)
        initial_state(x,data,seed,std)
        start=state_hash(x)
        torch.manual_seed(seed)
        info=train_arm(x,data,seq,"matched")
        assert len(info["losses"])==384
        store(m,"reference",seed,x.w.state_dict(),initial=start,trace=info,updates=384,questions=1536)
    x.prefix.cache_clear()
    x.w.requires_grad_(False)


def selector(x,m,cued):
    role="tuned" if cued else "wide"
    spec=variant(selected(m),"current") if cued else ("varied",2)
    corpus,ep=spec
    assert corpus=="varied"
    seeds=SEEDS if cued else LAB_FITS
    bank,vocab,text=setup(x,m)
    dev=sample(m,"dev",bank)
    data=None
    cpu=arrays(K/f"reuse/{m}/frame_pca.npz")
    for seed in seeds:
        if cued and not exists(m,"cued",seed):
            name,stop,tag=identify(m,seed,"current")
            _,row=validate(m,seed,"current")
            assert stop==2
            original=BUILD/m/name/tag/"ep02.pt"
            assert sha(original)==row["checkpoint"]
            state=torch.load(original,map_location="cpu",weights_only=True)
            store(m,"cued",seed,state,updates=448,questions=10752,epoch=2,corpus="varied",
                  archived=True,checkpoint=sha(original),development=row["development"])
        if exists(m,role,seed):
            continue
        if cued and ep==2:
            p=destination(m,"cued",seed)
            _,rec=get_scores(p)
            store(m,role,seed,arrays(p),updates=448,questions=10752,epoch=2,corpus=corpus,
                  archived=True,checkpoint=rec["checkpoint"],development=rec["development"])
            continue
        tag="current" if cued else "blind"
        pilot=cued and seed==PILOT
        name=corpus if pilot else f"review_{role}_{seed}"
        root=BUILD/m/name/tag
        path=root/f"ep{ep:02d}.pt"
        trace=root/"trace.json"
        if not trace.is_file() or len(read(trace)["records"])<=ep:
            assert not pilot
            if data is None:
                data,_=train_inputs(m,bank,True)
            args=Namespace(model=m,name=name,seed=seed,epochs=6,stop_epoch=ep,batch=24,eval_batch=16,
                           lr=.0004,bias_lr=.004,locality=4.,dense=False,extra=True,varied=True,
                           prior_only=False,comparison=role)
            fit(args,x,bank,vocab,text,data,dev,not cued)
        tr=read(trace)
        settings=tr["settings"]
        assert settings["seed"]==seed and settings["varied"] and settings["extra"]
        assert settings["epochs"]==6 and settings.get("stop_epoch",ep)==ep and settings["batch"]==24
        row=tr["records"][ep]
        assert sha(path)==row["checkpoint"] and sha(path.with_suffix(".npz"))==row["pred"]
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as log:
            rates=dev_rate(log["logits"])
        assert abs(rates-row["development"]["redirect_pair"])<=.005001
        weights=torch.load(path,map_location="cpu",weights_only=True)
        if not cued:
            weights=compile_width(m,cpu,compile_parameters(m,weights,cpu))
            FullWidthWriter(m,weights)
        store(m,role,seed,weights,epoch=ep,updates=224*ep,questions=5376*ep,corpus=corpus,
              archived=pilot,checkpoint=sha(path),development=row["development"],trace=tr)
        gc.collect()
        torch.cuda.empty_cache()


def adapt(x,m):
    support=load_support(m)
    labels=tuple(torch.from_numpy(v) for v in targets())
    x.audio=x.prefix=no_reread
    training=reader_for(x,m,support[0])
    stop=read(HERE/"evidence/natural/lock.json")["models"][m]["supervised_epochs"]
    assert stop=={"qwen":4,"dasheng":1}[m]
    for seed in LAB_FITS:
        if exists(m,"lab",seed):
            continue
        wide=destination(m,"wide",seed)
        _,wide_proof=get_scores(wide)
        assert wide_proof["identity"]==metadata(m,"wide",seed)
        stamp=dict(job=metadata(m,"lab",seed),wide=sha(wide),horizon=stop)
        torch.manual_seed(seed)
        net=Update(FullWidthWriter(m,arrays(wide)).params,support[-1]).to(x.device)
        opt=torch.optim.AdamW([dict(params=[net.delta["gain"],net.delta["offset"]],lr=CONFIG["lr"]),
                               dict(params=[net.delta["key"]],lr=CONFIG["score_lr"])],
                               betas=(.9,CONFIG["beta2"]),weight_decay=CONFIG["decay"])
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CONFIG["epochs"]*1888//CONFIG["batch"],
                                                         eta_min=CONFIG["lr"]*CONFIG["end"])
        local=WORK/m/f"lab-progress-{seed}.pt"
        trace=[]
        start=time.monotonic()
        elapsed=0.
        devices=[]
        if local.exists():
            record=torch.load(local,weights_only=True,map_location="cpu")
            assert record["identity"]==stamp
            net.load_state_dict(record["weights"])
            opt.load_state_dict(record["optimizer"])
            sched.load_state_dict(record["scheduler"])
            trace=record["trace"]
            elapsed=record["elapsed"]
            devices=record["devices"]
        devices.append(dict(first_update=len(trace)+1,device=torch.cuda.get_device_name()))
        print("fitting Lab",m,seed,"from step",len(trace),"to",stop*236,flush=True)
        for ep,indices,layouts in order(seed):
            assert len(indices)==236
            for j,(idx,layout) in enumerate(zip(indices,layouts,strict=True)):
                if (ep-1)*236+j<len(trace):
                    continue
                opt.zero_grad(set_to_none=True)
                total,ce,delta=step(net,training,support,labels,idx,layout,0.)
                total.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),CONFIG["clip"],error_if_nonfinite=True)
                opt.step()
                sched.step()
                trace.append([float(v.detach()) for v in (total,delta,norm)])
                if (j+1)%59==0:
                    seconds=round(elapsed+time.monotonic()-start,1)
                    print(m,"lab",seed,ep,j+1,seconds,"s",round(np.mean([r[0] for r in trace[-59:]]),5),flush=True)
                    resume_checkpoint(local,dict(identity=stamp,trace=trace,elapsed=seconds,devices=devices,
                                      weights=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict()))
            if ep==stop:
                break
        assert len(trace)==stop*236 and sched.last_epoch==len(trace) and np.isfinite(trace).all()
        store(m,"lab",seed,net.compiled(),epoch=stop,updates=len(trace),questions=stop*1888,wide=sha(wide),
              trace=trace,devices=devices,elapsed=round(elapsed+time.monotonic()-start,1))


if __name__=="__main__":
    check_guard()
    assert sha(DESIGN)==PROTOCOL
    m,*stages=sys.argv[1:]
    assert stages and stages==[s for s in ("reference","cued","wide","lab") if s in stages]
    x=load_model(m)
    for stage in stages:
        if stage=="reference":
            old_reference(x,m)
        elif stage=="lab":
            adapt(x,m)
        else:
            selector(x,m,stage=="cued")
        gc.collect()
        torch.cuda.empty_cache()
