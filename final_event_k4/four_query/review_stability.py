"""Fixed-size independent sample of Qwen fits after seeing the ten-fit result.

Reuse the exact three training routines. The two seed lists and the study
identity are local to this entry point. Their names are disjoint from all
earlier fits. No model is excluded by a training flag.
"""
from pathlib import Path
import gc
import os
import sys
import numpy as np

from review_lock import (K,HERE,OUT,WORK,WIDTH,LAB_FITS,OLD_FITS,SEEDS,read,sha,freeze,
                         verify,lock_path,role_path,get_scores,manifest,check_human)
from review_human import sample,exchange_groups,DRAWS,NAT
from review_device import DEVICE
from cohorts import write_scores,digest

STUDY=OUT/"stability"
CACHE=WORK/"stability"
DESIGN=HERE/"stability.md"
PROTOCOL="13b79337009b4dbba964664aa52a574083b19b50f682a908a35d65946fed1722"
MODEL="qwen"
REF=tuple(range(3101,3131))
SUP=tuple(range(4101,4131))
SIDES=dict(reference=REF,wide=SUP,lab=SUP)
SPLITS=("original","stress")
N=len(REF)
assert N==len(SUP)==30 and len(set(REF+SUP+OLD_FITS+LAB_FITS+SEEDS))==86


def design():
    assert sha(DESIGN)==PROTOCOL
    assert verify("natural")=="4de3d4561bd9372e0ef1a5876bb81f8d60905bb906575b0936dd519400d04f53"
    assert sha(OUT/"human.json")=="08e81eefe8bc33d238738ab30d194c1db22b8177023c84ca4e083085572a60e4"
    scripts=("review_stability","review_human","review_human_test","review_lock","review_infer",
             "review_device","review_fits","launch","screen","replicate","natural_fit")
    source=[HERE/f"{s}.py" for s in scripts]+[lock_path("natural"),OUT/"human.json",DESIGN]
    for s in SPLITS:
        check_human(MODEL,s)
        source.extend(OUT/f"{MODEL}-{s}{end}" for end in (".npz",".json","-files.json"))
    return dict(design=PROTOCOL,device=DEVICE,model=MODEL,reference=list(REF),parents=list(SUP),
                draws=DRAWS,files={str(p):sha(p) for p in source})


def verify_design():
    path=STUDY/"design.json"
    assert read(path)==design()
    return sha(path)


def chronology(role,s):
    p=role_path(MODEL,role,s)
    weights,meta=get_scores(p)
    item=meta["identity"]
    assert item["model"]==MODEL and item["role"]==role and item["seed"]==s
    assert item["protocol"]==(PROTOCOL if s in REF+SUP else read(lock_path("natural"))["protocol"])
    assert all(sha(Path(path))==value for path,value in item["inputs"].items())
    assert meta["device"]==DEVICE and all(np.isfinite(x).all() for x in weights.values())
    assert (meta["updates"],meta["questions"])==dict(reference=(384,1536),wide=(448,10752),lab=(944,7552))[role]
    if role=="reference":
        assert set(weights)=={"scale","bias","tokens"}
        correct=np.array(meta["trace"]["correct"])
        assert correct.shape==(384,) and ((correct>=0)&(correct<=4)).all()
        train=100*float(correct[192:].sum())/768
        rec=dict(train=train,flag=train<=50)
    else:
        assert set(weights)=={"key","gain","offset"}
        assert all(v.shape==(4,WIDTH[MODEL]) for v in weights.values())
        if role=="wide":
            steps=meta["trace"]["records"]
            assert meta["corpus"]=="varied" and meta["epoch"]==2 and len(steps)==3
            assert steps[2]["epoch"]==2 and steps[2]["development"]==meta["development"]
            train=steps[2]["train"]
            rec=dict(train=train,flag=train<=50,development=meta["development"]["redirect_pair"])
        else:
            assert meta["epoch"]==4 and len(meta["trace"])==944
            assert all(x["device"]==DEVICE for x in meta["devices"])
            assert meta["wide"]==sha(role_path(MODEL,"wide",s))
            rec=dict(parent=meta["wide"])
    return dict(seed=s,scores=sha(p),ledger=sha(p.with_suffix(".json")),**rec)


def ledger(ref=REF,sup=SUP):
    return {role:[chronology(role,s) for s in ids] for role,ids in
            (("reference",ref),("wide",sup),("lab",sup))}


def lock():
    header=verify_design()
    records=ledger()
    assert all(len({v["seed"] for v in table})==30 for table in records.values())
    return dict(design=header,weights=records,analysis=sha(HERE/"stability_scores.py"))


def check():
    path=STUDY/"lock.json"
    assert read(path)==lock()
    return sha(path)


def train(x):
    import review_fits as f
    # Only this invocation uses the extra seed ranges and the separate protocol.
    assert f.OLD_FITS==OLD_FITS and f.LAB_FITS==LAB_FITS
    f.OLD_FITS,f.LAB_FITS,f.PROTOCOL=REF,SUP,PROTOCOL
    for start in (f.old_reference,lambda x,m:f.selector(x,m,False),f.adapt):
        start(x,MODEL)
        gc.collect()
        f.torch.cuda.empty_cache()


def row_path(split,i):
    return CACHE/split/"records"/f"{i:03d}.npz"


def info_path(split):
    return STUDY/f"{split}-files.json"


def byte_dimensions(split,role):
    return (len(manifest(split)),N)+((4,) if role=="reference" else ())+(8*WIDTH[MODEL],)


def files(split,identity):
    proof=read(info_path(split))
    assert proof["lock"]==identity and proof["split"]==split and proof["device"]==DEVICE
    assert proof["features"]==read(OUT/f"{MODEL}-{split}-files.json")["acoustic"]
    assert len(proof["rows"])==len(manifest(split)) and set(proof["records"])==set(SIDES)
    for role in SIDES:
        assert proof["records"][role]["shape"]==list(byte_dimensions(split,role))
    return proof


def ingest(x,split,identity):
    from review_infer import torch,arrays,FullWidthWriter,raw_original,prefix,pack,write_states
    rows=manifest(split)
    ref=[{k:v.to(x.device) for k,v in arrays(role_path(MODEL,"reference",s)).items()} for s in REF]
    fixed={role:[FullWidthWriter(MODEL,arrays(role_path(MODEL,role,s))) for s in SUP] for role in ("wide","lab")}
    frozen=read(NAT/"qwen-test-ingest.json") if split=="original" else None
    expected=read(OUT/f"{MODEL}-{split}-files.json")["acoustic"]
    result=dict(lock=identity,split=split,features=expected,device=DEVICE,
                torch=str(torch.__version__),records={},rows=[])
    for i,c in enumerate(rows):
        p=row_path(split,i)
        claim=dict(split=split,index=i,lock=identity,features=expected[i],device=DEVICE)
        if p.with_suffix(".json").is_file():
            _,stamp=get_scores(p)
            assert stamp["inputs"]==claim
        else:
            if frozen:
                frames=raw_original(MODEL,i,c,frozen)
            else:
                assert sha(Path(c["path"]))==c["wave"]
                frames=x.audio(c["path"]).cpu().contiguous()
                x.audio.cache_clear()
            assert frames.dtype==torch.bfloat16 and frames.size(1)==WIDTH[MODEL]
            assert digest(frames.contiguous().view(torch.uint8).numpy())==expected[i]
            values={role:np.stack([np.frombuffer(w.ingest(frames),dtype=np.uint8) for w in group])
                    for role,group in fixed.items()}
            assert all(torch.equal(x.template(q)[0],x.template(None)[0]) for q in c["stems"])
            cache=prefix(x,frames.to(x.device))
            states=torch.cat([write_states(x,cache,c["stems"],ref[j:j+2]) for j in range(0,N,2)])
            assert states.shape==(N,4,4,WIDTH[MODEL])
            values["reference"]=pack(states,WIDTH[MODEL]).reshape(N,4,-1)
            stamp=write_scores(p,values,dict(inputs=claim))
            del states,cache,frames
            x.template.cache_clear()
        result["rows"].append(stamp["scores"])
        if not i or (i+1)%10==0:
            print(split,"wrote",i+1,"/",len(rows),flush=True)
    data=storage(split,result)
    for k,v in data.items():
        result["records"][k]=dict(shape=list(v.shape),sha=digest(v))
    freeze(info_path(split),result)
    files(split,identity)


def storage(split,meta):
    # Only the ingestion process sees frames. Verify every stored byte at retrieval.
    out={role:np.empty(byte_dimensions(split,role),dtype=np.uint8) for role in SIDES}
    for i,want in enumerate(meta["rows"]):
        values,record=get_scores(row_path(split,i))
        assert record["scores"]==want and set(values)==set(SIDES)
        for k,v in values.items():
            assert v.dtype==np.uint8 and v.shape==out[k][i].shape
            out[k][i]=v
    for k,r in meta["records"].items():
        assert digest(out[k])==r["sha"]
    return out


def output(split):
    return STUDY/f"{split}.npz"


def retrieve(x,split,identity):
    from review_infer import torch,no_reread,encode_stems,Direct,T,early_scores,score
    x.audio=x.prefix=no_reread
    records=files(split,identity)
    data=storage(split,records)
    proof=dict(split=split,lock=identity,device=DEVICE,torch=str(torch.__version__),
               files=sha(info_path(split)),parts={})
    groups=exchange_groups(*sample(split))
    swaps=np.empty(2*len(groups),dtype=int)
    swaps[groups]=groups[:,::-1]
    assert np.array_equal(swaps[swaps],np.arange(len(swaps)))
    stems=[c["stems"] for c in manifest(split)]
    vocabulary=sorted({s for row in stems for s in row})
    ids=encode_stems(vocabulary,stems,x.device)
    models={t:Direct(x,vocabulary,T[MODEL],t) for t in (False,True)}
    x.template.cache_clear()
    results={}
    for role,seeds in SIDES.items():
        for j,s in enumerate(seeds):
            tag=f"{role}-{s}"
            p=CACHE/split/"reads"/(tag+".npz")
            single=data[role][:,j].copy()
            claim=dict(lock=identity,split=split,tag=tag,bytes=digest(single),device=DEVICE)
            if p.with_suffix(".json").is_file():
                z,meta=get_scores(p)
                assert meta["inputs"]==claim
            else:
                if role=="reference":
                    z=dict(matched=early_scores(models[False],MODEL,single,ids,role,batch=12))
                else:
                    z={role:score(models[True],MODEL,single,ids,batch=12)}
                    if role=="lab":
                        z["swap_lab"]=score(models[True],MODEL,single[swaps],ids,batch=12)
                meta=write_scores(p,z,dict(inputs=claim))
            proof["parts"][tag]=meta["scores"]
            for k,v in z.items():
                results.setdefault(k,[]).append(v)
            print(split,"read",tag,flush=True)
    scores={k:np.stack(v,1) for k,v in results.items()}
    path=output(split)
    if path.with_suffix(".json").is_file():
        old,record=get_scores(path)
        assert all(old[k].tobytes()==v.tobytes() for k,v in scores.items())
        assert all(record[k]==v for k,v in proof.items())
    else:
        write_scores(path,scores,proof)
    load(split,identity)


def load(split,identity):
    files(split,identity)
    data,rec=get_scores(output(split))
    assert rec["device"]==DEVICE and rec["files"]==sha(info_path(split))
    assert rec["lock"]==identity and rec["split"]==split
    assert set(rec["parts"])=={f"{role}-{s}" for role,ids in SIDES.items() for s in ids}
    assert set(data)=={"matched","wide","lab","swap_lab"}
    for k,v in data.items():
        assert v.dtype==np.float32 and np.isfinite(v).all()
        assert v.shape==(len(manifest(split)),N)+((4,) if k=="matched" else ())+(4,2,2)
    common,_=check_human(MODEL,split)
    return {**data,"text":common["text"],"native":common["native"]}


def run(stage):
    # Restrict the card inventory exactly as in review_device. All account
    # clients remain visible to the shared launcher's process and lock checks.
    from launch import dispatch,run as launch
    assert os.sched_getaffinity(0)<=set(range(4))
    query=dispatch.query
    def inventory(kind,columns):
        rows=query(kind,columns)
        if kind=="gpu":
            rows=[r for r in rows if r["name"]==DEVICE]
        return rows
    dispatch.query=inventory
    try:
        rc=launch(MODEL,"review_stability",[stage])
        if rc:
            raise SystemExit(rc)
    finally:
        dispatch.query=query


def worker(stage):
    from worker import check_guard,load_model
    import torch
    check_guard()
    assert torch.cuda.get_device_name()==DEVICE
    identity=verify_design() if stage=="train" else check()
    x=load_model(MODEL)
    if stage=="train":
        train(x)
        ledger()
    else:
        with torch.no_grad():
            for split in SPLITS:
                (ingest if stage=="ingest" else retrieve)(x,split,identity)
                gc.collect()
                torch.cuda.empty_cache()


if __name__=="__main__":
    assert __debug__
    args=sys.argv[1:]
    if args==["plan"]:
        STUDY.mkdir(exist_ok=True,parents=True)
        freeze(STUDY/"design.json",design())
        print("Training identity",verify_design())
    elif args in (["lock"],["check"]):
        if args==["lock"]:
            freeze(STUDY/"lock.json",lock())
        print("Locked study",check())
    else:
        mode,action=args
        assert action in ("train","ingest","read") and mode in ("run",MODEL)
        (run if mode=="run" else worker)(action)
