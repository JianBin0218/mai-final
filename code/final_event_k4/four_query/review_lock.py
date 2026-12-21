"""Bind follow-up weights, source groups and inference code before evaluation.

This module never imports a model. Verification works from the score archive
without the original audio or GPU caches.
"""
import sys
import re
from pathlib import Path
import numpy as np
from budget_design import (K,HERE,WORK,OUT,CORPORA,STOPS,PROTOCOL,DESIGN,SEEDS,PILOT,MODELS,
         LAB_FITS,OLD_FITS,EQUAL,inputs,decide,dev_rate,path,check_snapshot,schedule_check,
         variant,selected,read,sha,freeze,get_scores)
from measures import BITS
from review_human import NAT,sample,exchange_groups
from review_budget import wave_audit,wave_files

Q=HERE/"evidence"
FAMILIES={"controlled":("discovery","confirmation"),"natural":("original","stress")}
WIDTH={"qwen":4096,"dasheng":3584}
ORDER={"reference":OLD_FITS,"wide":LAB_FITS,"lab":LAB_FITS,"cued":SEEDS,"tuned":SEEDS}


def family(split):
    match,=[family for family,splits in FAMILIES.items() if split in splits]
    return match


def roles(m,split):
    if split=="discovery":
        keys=["equal","selected","tuned"]
    elif split=="confirmation":
        keys=["fixed","matched","equal","selected","cued","tuned"]
    else:
        keys=["wide","lab","reference","equal","selected"]
    if variant(selected(m))==EQUAL:
        keys.remove("selected")
    if m=="dasheng" and "tuned" in keys:
        keys.remove("tuned")
    return keys


def tags(m,split):
    return [(role,s) for role in roles(m,split) for s in ORDER.get(role,SEEDS)]


def name(role,s):
    return f"{role}-{s}"


def manifest(split):
    if family(split)=="natural":
        return sample(split)[0]
    src=read(OUT/"waves.json" if split=="confirmation" else Q/"mixtures.json")
    g=src["groups"]
    assert len(g)==(80 if split=="discovery" else 40)
    for group in g:
        rows=group["clips"]
        assert np.array_equal([r["bits"] for r in rows],BITS)
        assert len(set(rows[0]["stems"]))==4 and all(r["stems"]==rows[0]["stems"] for r in rows)
    return [r for group in g for r in group["clips"]]


def check_sources(kind):
    assert kind in FAMILIES and sha(DESIGN)==PROTOCOL
    assert sha(HERE/"review_reference.md")=="d897e375095602044b0194e0c1032a0eeea7e9abed980ac0219e985e070e96b1"
    assert sha(HERE/"review_scope.md")=="d03fd9229fb6f3d8fd4a96a315ce2295bbde7a2e30b1f2d13251c48537938592"
    h=(OUT/"stress.json",OUT/"stress_audio.json")
    c=(OUT/"parents.json",OUT/"waves.json")
    assert read(h[1])["selection"]==sha(h[0])=="3f648dc987188a2556f5c3ee498b98ed7593bcc24daf663948373c1d077e2720"
    assert read(c[1])["proposal"]==sha(c[0])=="37bf864da766cc67b066d46d2138f93a836f7379d7669ea11d825409e7f1da1e"
    assert read(c[0])["protocol"]==read(h[0])["protocol"]==PROTOCOL
    stress=manifest("stress")
    old=read(NAT/"sources.json")
    before=old["recordings"]+old["support"]+read(K/"reuse/field.json")["recordings"]
    fresh=[r for g in read(c[0])["groups"] for r in g]
    assert all(sum(r["bits"]) in (1,3) for r in stress)
    assert read(h[0])["balanced"]==1 and read(h[0])["mixed_uploaders"]==21
    assert all(all(b[k]==v for k,v in a.items()) for a,b in zip(read(h[0])["recordings"],stress,strict=True))
    assert not ({r["id"] for r in stress}&{r["id"] for r in before if "id" in r})
    assert all(sum(r["bits"])==2 for r in old["recordings"])
    assert read(c[0])["earlier_uploaders"]==sum(not r["strict"] for r in fresh)==141
    assert len({r["target"] for r in fresh})==18
    assert not read(c[1])["excluded"]
    blocked=read(K/"reuse/exclusions.json")
    assert set(blocked["parent_ids"]).isdisjoint(r["id"] for r in fresh)
    assert {r["stem"] for r in fresh}<={q["stem"] for a in read(K/"coupling/training.json") for q in a["questions"]}
    pairs={tuple(v) for v in blocked["training_pairs"]}
    for spec,g in zip(read(c[0])["groups"],read(c[1])["groups"],strict=True):
        assert [a["sha256"] for a in spec]==[x["sha256"] for x in g["sources"]]
        assert [a["stem"] for a in spec]==g["clips"][0]["stems"]
        assert all(tuple(sorted((a["target"],b["target"]))) not in pairs for a in spec[:2] for b in spec[2:])
    assert len({r["author"] for r in stress})==len(stress)==20
    assert not ({r["author"] for r in stress}&{r["author"] for r in before})
    assert not ({r["file"] for r in stress}&{r["file"] for r in before})
    assert len(exchange_groups(*sample("original")))==50
    assert len(exchange_groups(*sample("stress")))==10
    assert len({r["uploader_hash"] for r in fresh})==len({r["id"] for r in fresh})==len(fresh)==160
    historic=[r for p in (Q/"parents.json",Q/"transfer/parents.json") for g in read(p)["groups"] for r in g]
    assert not ({r["id"] for r in fresh}&{r["id"] for r in historic})
    assert not ({r["uploader_hash"] for r in fresh}&
                ({r["author"] for r in stress+before}|{r["uploader_hash"] for r in historic}))
    pcs=[r["pcm"] for g in read(c[1])["groups"] for r in g["sources"]]+[r["pcm"] for r in stress]
    assert len(set(pcs))==180
    assert set(pcs).isdisjoint(r["pcm"] for r in read(NAT/"audio.json")["files"].values())
    assert len(manifest("discovery"))==320 and len(manifest("confirmation"))==160
    names=["review_lock","review_infer","review_cues","review_human","review_fits","review_sources","review_scope",
           "budget_train","budget_design","budget_audio","read_fixed","cohorts","four","fixed","full_width","codec"]
    files=[HERE/f"{a}.py" for a in names]
    files.extend([HERE/"review_budget.py",HERE/"expand.py",*wave_files()])
    files.extend([K/f"reuse/{n}.py" for n in ("acoustic","worker","memory","positions")])
    files.extend([K/"coupling/sources.py",K/"coupling/pairing.py",K/"reuse/exclusions.json",HERE/"rates.py",
                  HERE/"review_scope.md",DESIGN,HERE/"review_reference.md",*c,*h,Q/"mixtures.json",Q/"parents.json",Q/"transfer/parents.json",
                  K/"reuse/reader.py",K/"reuse/field.json",K/"coupling/measures.py",
                  NAT/"sources.json",NAT/"audio.json",NAT/"lock.json"])
    return {str(p):sha(p) for p in files}


def reconstruct_selection(m):
    """Select from the raw pilot logits in the package, independent of the local build tree."""
    prior,trace=get_scores(Q/f"{m}-development.npz")
    spec=inputs(m)
    info={}
    for method in ("blind","current","matched"):
        rows=[]
        for c in CORPORA:
            for ep in STOPS:
                if method=="matched":
                    snapshot=check_snapshot(m,c,PILOT,ep,spec)
                    rate,stamp=snapshot["M"],snapshot["scores"]
                else:
                    name=c+"_"+method
                    rate=dev_rate(prior[f"{name}_ep{ep:02}"])
                    stamp=trace["pilots"][name]["records"][ep]["pred"]
                rows.append(dict(corpus=c,epoch=ep,M=rate,hash=stamp))
        info[method]=decide(rows)
    assert info==selected(m)
    assert variant(info,"blind")==EQUAL and variant(info,"current")==("varied",4 if m=="qwen" else 2)
    return info


def role_path(m,role,s):
    if role=="matched":
        return K/f"coupling/{m}/fit/{s}/matched.pt"
    if role=="fixed":
        return Q/f"writers/{m}-{s}.npz"
    if role in ("equal","selected"):
        c,ep=EQUAL if role=="equal" else variant(selected(m))
        return path(m,c,s,ep)
    return OUT/m/f"{role}-{s}.npz"


def model_files(m,kind):
    files={}
    wave_audit(m)
    if kind=="controlled":
        config=reconstruct_selection(m)
        spec=inputs(m)
        parity=OUT/m/"vectorization.json"
        check=read(parity)
        assert check["calls"]==16 and check["state_relative"]<.12 and check["max_logit"]<1.5
        files[str(parity)]=sha(parity)
        for c in CORPORA:
            for ep in STOPS:
                pilot=path(m,c,PILOT,ep)
                files[str(pilot)]=sha(pilot)
                files[str(pilot.with_suffix(".json"))]=sha(pilot.with_suffix(".json"))
        schedules=set()
        for seed in SEEDS:
            p=OUT/m/f"order-{seed}.npz"
            seq,record=get_scores(p)
            assert record["seed"]==seed and record["steps"]==224 and sha(p) not in schedules
            schedules.add(sha(p))
            files[str(p.with_suffix(".json"))]=sha(p.with_suffix(".json"))
            schedule_check(seq["sequence"],6)
            files[str(p)]=sha(p)
            for c,ep in (EQUAL,variant(config)):
                row=check_snapshot(m,c,seed,ep,spec)
                assert row["order"]==sha(p)
                prior=read(role_path(m,"matched",seed).with_suffix(".json"))["initial"]
                assert all(row["initial"][k]==prior[k] for k in ("tokens","bias"))
                assert all(24%item["micro"]==0 for item in row["devices"])
        paths=[OUT/f"{m}-choice.json",Q/f"{m}-fresh.npz",Q/f"{m}-development.npz"]
        roles=("matched","equal","selected","fixed","cued","tuned")
    else:
        paths=[NAT/f"{m}-test-ingest.npz",NAT/f"{m}-test-read.npz",NAT/"support_labels.json"]
        roles=("reference","wide","lab","equal","selected")
        paths.append(OUT/f"{m}-choice.json")
        reconstruct_selection(m)
    for r in roles:
        for seed in ORDER.get(r,SEEDS):
            p=role_path(m,r,seed)
            if r in ("selected","equal"):
                c,ep=EQUAL if r=="equal" else variant(selected(m))
                check_snapshot(m,c,seed,ep,inputs(m))
            if r=="matched":
                assert read(p.with_suffix(".json"))["checkpoint"]==sha(p)
            if r in ORDER:
                weights,meta=get_scores(p)
                ide=meta["identity"]
                assert (ide["model"],ide["role"],ide["seed"],ide["protocol"])==(m,r,seed,PROTOCOL)
                assert all(sha(Path(k))==value for k,value in ide["inputs"].items())
                assert all(np.isfinite(w).all() for w in weights.values())
                if r=="reference":
                    assert meta["updates"]==384 and meta["questions"]==1536
                    assert len(meta["trace"]["losses"])==384 and np.isfinite(meta["trace"]["losses"]).all()
                if r in ("cued","wide","tuned"):
                    ep=4 if m=="qwen" and r=="tuned" else 2
                    assert meta["corpus"]=="varied" and meta["updates"]==ep*224 and meta["questions"]==ep*5376
                if r=="lab":
                    assert meta["wide"]==sha(role_path(m,"wide",seed))
                    assert set(weights)=={"key","gain","offset"}
                    assert all(t.shape==(4,WIDTH[m]) for t in weights.values())
                    ep={"qwen":4,"dasheng":1}[m]
                    assert meta["epoch"]==ep and meta["updates"]==ep*236
                    assert len(meta["trace"])==ep*236 and np.isfinite(meta["trace"]).all()
            files[str(p)]=sha(p)
            if p.with_suffix(".json").is_file():
                files[str(p.with_suffix(".json"))]=sha(p.with_suffix(".json"))
    for p in [*paths,K/f"reuse/{m}/frame_pca.npz",OUT/f"{m}-encoder.json"]:
        files[str(p)]=sha(p)
    return files


def design(kind):
    return dict(family=kind,protocol=PROTOCOL,sources=check_sources(kind),
                models={m:model_files(m,kind) for m in MODELS},
                samples={split:len(manifest(split)) for split in FAMILIES[kind]})


def lock_path(kind):
    return OUT/f"lock-{kind}.json"


def verify(kind):
    assert read(lock_path(kind))==design(kind)
    return sha(lock_path(kind))


def archive(m,split):
    return OUT/f"{m}-{split}.npz"


def wall(m,split):
    return WORK/m/"evaluation"/split


def read_output(m,split):
    result,proof=get_scores(archive(m,split))
    kind=family(split)
    assert proof["model"]==m and proof["split"]==split and proof["lock"]==sha(lock_path(kind))
    assert proof["ingestion"]==sha(OUT/f"{m}-{split}-files.json")
    records=read(OUT/f"{m}-{split}-files.json")
    assert records["model"]==m and records["split"]==split and records["lock"]==proof["lock"]
    assert all(np.isfinite(v).all() and v.dtype==np.float32 for v in result.values())
    files=records["files"]
    n=len(manifest(split))
    assert set(files)==set(proof["parts"])=={name(role,s) for role,s in tags(m,split)}
    assert len(records["acoustic"])==len(records["parts"])==n
    assert all(re.fullmatch("[0-9a-f]{64}",h) for h in records["acoustic"]+records["parts"])
    assert all(re.fullmatch("[0-9a-f]{64}",part["scores"]) for part in proof["parts"].values())
    if split=="discovery" and "tuned" in roles(m,split):
        assert records["frame_file"]==read(Q/f"{m}-fresh.json")["packet_id"]
    if split=="original":
        assert records["acoustic"]==read(NAT/f"{m}-test-ingest.json")["features"]
        old,_=get_scores(NAT/f"{m}-test-ingest.npz")
        for key in ("native","text"):
            assert np.array_equal(old[key][:,None],result[key])
    if split=="stress":
        raw,a=get_scores(OUT/f"{m}-stress-raw.npz")
        assert a["lock"]==proof["lock"] and a["scores"]==records["raw"]
        assert all(np.array_equal(raw[k],result[k]) for k in ("native","text"))
    for tag,h in files.items():
        role=tag.split("-")[0]
        assert re.fullmatch("[0-9a-f]{64}",h["sha"])
        per=1 if role in ("wide","lab","fixed") else 4
        assert h["size"]==n*per*8*WIDTH[m]
    return result,proof["scores"]


def check_scores(m,split):
    assert family(split)=="controlled"
    data,stamp=read_output(m,split)
    n=len(manifest(split))//4
    assert set(data)=={"matched","equal","selected","fixed","tuned","cued"}
    for k,v in data.items():
        shape=(n,6,4,4)+(() if k=="fixed" else ((3,) if k in ("cued","tuned") else (4,)))+(2,2)
        assert v.shape==shape,(m,k,v.shape,shape)
    if split=="discovery":
        earlier,_=get_scores(Q/f"{m}-fresh.npz")
        assert np.array_equal(data["matched"],earlier["matched"])
        assert np.array_equal(data["cued"],earlier["intervention"][:,:,:,:,:3])
        assert np.array_equal(data["fixed"],earlier["fixed"])
    if m=="dasheng":
        assert np.array_equal(data["cued"],data["tuned"])
    if variant(selected(m))==EQUAL:
        assert np.array_equal(data["equal"],data["selected"])
    return data,stamp


def check_human(m,split):
    assert family(split)=="natural"
    data,stamp=read_output(m,split)
    assert set(data)=={"matched","native","text","wide","lab","swap_lab","equal","selected"}
    extra={k:data.pop(k) for k in ("equal","selected")}
    assert all(a.shape==(len(manifest(split)),len(SEEDS),4,4,2,2) for a in extra.values())
    if variant(selected(m))==EQUAL:
        assert np.array_equal(extra["equal"],extra["selected"])
    n=len(manifest(split))
    for k,v in data.items():
        fits=1 if k in ("native","text") else len(OLD_FITS)
        assert v.shape==(n,fits)+((4,) if k=="matched" else ())+ (4,2,2)
    return data,stamp


if __name__=="__main__":
    action,kind=sys.argv[1:]
    assert __debug__ and kind in FAMILIES and action in ("lock","check")
    if action=="lock":
        freeze(lock_path(kind),design(kind))
    print(kind,verify(kind))
