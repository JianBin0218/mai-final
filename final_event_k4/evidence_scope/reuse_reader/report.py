from collections import Counter
from statistics import mean
import csv,sys
import numpy as np
from study import D,E,S,MODELS,cases,seal,pid,read,digest,write_fixed

def packets():
    source=cases();stamp=seal();cpu=read(D/"flan.json");assert cpu["stamp"]==stamp
    evidence={};rows={};files={}
    for m in MODELS:
        f=D/(m+".json");new=read(f);assert new["stamp"]==stamp
        files[m]=digest(f);base={r["key"]:r for r in read(S/(m+".json"))["results"]};assert base.keys()==source.keys()
        records={}
        for k,r in source.items():
            for cond,v in r["conditions"].items():
                b=base[k]["conditions"][cond]["arms"];g=v["gate"];cache=b["fact"];direct=b["listen"];hit=g["action"]=="reuse"
                assert cache["action"]==g["action"] and direct["read"]==1
                methods={}
                def add(name,reply,ms,reads):
                    pack=dict(history=v["history"],question=r["question"],reference=r["reference"],response=reply)
                    i=pid(pack);assert evidence.setdefault(i,pack)==pack
                    methods[name]=dict(id=i,ms=ms,reads=reads)
                add("direct",direct["reply"],direct["read_ms"],1)
                add("deployed",cache["reply"],cache["gate_ms"]+cache["read_ms"],cache["read"])
                for reader,archive in (("flan",cpu),("native",new)):
                    for hist in ("cited","full"):
                        name=reader+"_"+hist
                        if hit:
                            gate=cpu["rows"][k][cond]["gate_ms"];out=archive["rows"][k][cond]["answers"][hist]
                            add(name,out["reply"],gate+out["ms"],0)
                        else:methods[name]=dict(methods["deployed"])
                records.setdefault(k,{})[cond]=dict(hit=hit,methods=methods)
        rows[m]=records
    return evidence,rows,files

def judge():
    from grade import Grader
    bank,links,files=packets();stamp=seal();store=E.parent/"cache/evidence_scope/reuse_grades"/stamp;store.mkdir(parents=True,exist_ok=True)
    net=Grader();keys=sorted(bank);scores={}
    for i in range(0,len(keys),6):
        batch=keys[i:i+6];need=[k for k in batch if not (store/(k+".json")).exists()]
        if need:
            for k,v in zip(need,net.score([dict(task="answer",**bank[k]) for k in need]),strict=True):write_fixed(store/(k+".json"),dict(id=k,**v))
        for k in batch:
            z=read(store/(k+".json"));assert z["id"]==k;scores[k]=z
    write_fixed(D/"graded.json",dict(stamp=stamp,archives=files,scores=scores,links=links))

def summarize():
    grade=read(D/"graded.json");bank,links,files=packets();assert grade["links"]==links and grade["archives"]==files and grade["scores"].keys()==bank.keys()
    scores=grade["scores"];groups={}
    for m in MODELS:
        groups[m]={}
        for cond in ("intact","witness","control"):
            use={k:c[cond] for k,c in links[m].items() if cond in c}
            for subset in ("all","reuse"):
                group={k:z for k,z in use.items() if subset=="all" or z["hit"]}
                table={};cohort=cond+"/"+subset
                if not group:groups[m][cohort]={};continue
                for name in next(iter(group.values()))["methods"]:
                    vs=[r["methods"][name] for r in group.values()];hits=[int(scores[v["id"]]["label"]=="fully") for v in vs]
                    comps={}
                    for other in ("deployed","direct","flan_full","native_cited"):
                        old=[int(scores[r["methods"][other]["id"]]["label"]=="fully") for r in group.values()]
                        ds=np.array(hits)-np.array(old);ix=np.random.default_rng(2026).integers(0,len(ds),(10000,len(ds)))
                        comps[other]=dict(gains=int((ds>0).sum()),losses=int((ds<0).sum()),interval=np.quantile(ds[ix].mean(1),[.025,.975]).tolist())
                    table[name]=dict(n=len(vs),full=sum(hits),reads=sum(v["reads"] for v in vs),mean_component_ms=mean(v["ms"] for v in vs),paired=comps)
                groups[m][cohort]=table
    write_fixed(D/"results.json",dict(grades=digest(D/"graded.json"),groups=groups))
def blind():
    bank,links,files=packets()
    ids={v["id"] for caseset in links.values() for conds in caseset.values() for z in conds.values() if z["hit"] for v in z["methods"].values()}
    write_fixed(D/"affected_blind.json",dict(archives=files,packets={k:bank[k] for k in sorted(ids)}))
if __name__=="__main__":
    if sys.argv[1]=="pack":blind()
    else:summarize()
