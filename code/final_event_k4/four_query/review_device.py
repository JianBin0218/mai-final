"""Sensitivity of the ten-fit comparison to the hardware used at retrieval.

Added while the natural reads were running after the scheduler assigned a
different device from the previous six-fit evaluation. The registered scores,
writing process, operating thresholds and seeds stay fixed. The extra scores
come from the same bytes and identical batches on an RTX A6000. Only the
100-file fit replication is repeated, including the paired Wide parents and
the exchange control. No waveform, new training or model selection is needed.
"""
import os
from pathlib import Path
import sys
import numpy as np

from review_lock import (OUT,HERE,WIDTH,archive,wall,sha,read,freeze,check_human,
                         get_scores,manifest,name,tags,verify,lock_path)
from review_human import sample,exchange_groups,estimate,DRAWS,VARIABLE
from cohorts import write_scores

DEVICE="NVIDIA RTX A6000"
SPLIT="original"
MODELS=("qwen","dasheng")


def target(m):
    return OUT/f"{m}-reread.npz"


def inputs(m):
    return dict(model=m,device=DEVICE,lock=sha(lock_path("natural")),
                scores=sha(archive(m,SPLIT)),bytes=sha(OUT/f"{m}-original-files.json"),
                readers={n:sha(HERE/f"{n}.py") for n in ("review_infer","read_fixed","four","launch")},
                script=sha(Path(__file__)))


def launch_a6000():
    """Run the unmodified launcher with a narrower list of eligible hardware.

    The account process check always includes all GPUs. Only the physical card
    inventory is restricted. The normal account lock and memory limits apply.
    """
    from launch import dispatch,run
    query=dispatch.query
    def inventory(kind,columns):
        rows=query(kind,columns)
        if kind=="gpu":
            rows=[r for r in rows if r["name"]==DEVICE]
            if not rows:
                raise RuntimeError(f"Retrieval sensitivity requires {DEVICE}")
        return rows
    dispatch.query=inventory
    try:
        assert os.sched_getaffinity(0)<=set(range(4))
        for m in MODELS:
            rc=run(m,"review_device",["read"])
            if rc:
                raise SystemExit(rc)
    finally:
        dispatch.query=query


def reread(m):
    from review_infer import (torch,check_guard,load_model,packets,binary,Direct,T,encode_stems,score,
                              early_scores,no_reread)
    check_guard()
    verify("natural")
    check_human(m,SPLIT)
    assert torch.cuda.get_device_name()==DEVICE
    ident=inputs(m)
    if target(m).with_suffix(".json").exists():
        _,stamp=get_scores(target(m))
        assert stamp["inputs"]==ident
        return
    info=read(OUT/f"{m}-original-files.json")
    packets(m,SPLIT,info)
    x=load_model(m)
    x.audio=x.prefix=no_reread
    rows=manifest(SPLIT)
    stems=[c["stems"] for c in rows]
    groups=exchange_groups(*sample(SPLIT))
    swaps=np.empty(len(rows),dtype=int)
    swaps[groups]=groups[:,::-1]
    assert np.array_equal(swaps[swaps],np.arange(len(rows)))
    by_role={}
    with torch.no_grad():
        vocab=sorted({s for q in stems for s in q})
        ids=encode_stems(vocab,stems,x.device)
        readers={t:Direct(x,vocab,T[m],t) for t in (False,True)}
        x.template.cache_clear()
        for role,seed in tags(m,SPLIT):
            if role not in ("wide","lab","reference"):
                continue
            tag=name(role,seed)
            p=wall(m,SPLIT)/"reread-a6000"/(tag+".npz")
            check=dict(**ident,tag=tag,record=info["files"][tag]["sha"],torch=str(torch.__version__))
            if p.with_suffix(".json").is_file():
                values,stamp=get_scores(p)
                assert stamp["inputs"]==check
            else:
                data=np.fromfile(binary(m,SPLIT,tag),dtype=np.uint8)
                if role=="reference":
                    data=data.reshape(len(rows),4,8*WIDTH[m])
                    values=dict(matched=early_scores(readers[False],m,data,ids,role,batch=12))
                else:
                    data=data.reshape(len(rows),8*WIDTH[m])
                    values={role:score(readers[True],m,data,ids,batch=12)}
                    if role=="lab":
                        values["swap_lab"]=score(readers[True],m,data[swaps],ids,batch=12)
                write_scores(p,values,dict(inputs=check))
            for key,v in values.items():
                by_role.setdefault(key,[]).append(v)
            print(DEVICE,m,tag,flush=True)
    output={k:np.stack(v,axis=1) for k,v in by_role.items()}
    assert set(output)==set(VARIABLE)
    write_scores(target(m),output,dict(inputs=ident,torch=str(torch.__version__)))


def analyze(m):
    prior,_=check_human(m,SPLIT)
    alt,proof=get_scores(target(m))
    assert proof["inputs"]==inputs(m) and set(alt)==set(VARIABLE)
    parts=read(archive(m,SPLIT).with_suffix(".json"))["parts"]
    base={parts[name(role,s)]["device"] for role,s in tags(m,SPLIT) if role in ("wide","reference","lab")}
    assert len(base)==1
    assert {v["torch"] for v in parts.values()}=={proof["torch"]}
    decisions={}
    for k,v in alt.items():
        ref=prior[k]
        assert v.dtype==ref.dtype and v.shape==ref.shape and np.isfinite(v).all()
        decisions[k]=dict(n=int(v.size//2),changed=int((v.argmax(-1)!=ref.argmax(-1)).sum()),
                          mean_abs_logit_change=float(np.abs(v-ref).astype(np.float64).mean()))
    assert sum(v["n"] for v in decisions.values())==56000
    selected=estimate(*sample(SPLIT),{**prior,**alt})
    registered=read(OUT/"human.json")["models"][m]["ten"]["standard"]
    assert registered==estimate(*sample(SPLIT),prior)
    return dict(primary=next(iter(base)),replay=DEVICE,scores=proof["scores"],
                decisions=decisions,alternative=selected,
                same_decisions={k:registered["decision"][k]==selected["decision"][k]
                                for k in registered["decision"]})


def report():
    verify("natural")
    return dict(primary=sha(OUT/"human.json"),draws=DRAWS,models={m:analyze(m) for m in MODELS})


if __name__=="__main__":
    assert __debug__
    if sys.argv[1:]==["run"]:
        launch_a6000()
    elif sys.argv[1:]==["complete"]:
        summary=report()
        freeze(OUT/"retrieval.json",summary)
        for m,v in summary["models"].items():
            print(m,v["primary"],"to",DEVICE,v["decisions"],v["same_decisions"],
                  v["alternative"]["contrasts"]["original"])
    else:
        model,action=sys.argv[1:]
        assert action=="read" and model in MODELS
        reread(model)
