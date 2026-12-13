from collections import defaultdict,Counter
from statistics import mean
import numpy as np
from study import HERE,OUT,MODELS,ARMS,build,read,digest,write_fixed
from grade_packets import literal_bit


def change(cases,func):
    if not cases:return None
    groups=defaultdict(list)
    for r in cases:groups[r["pair"]].append(func(r))
    units=sorted(groups)
    sizes=np.array([len(groups[k]) for k in units])
    sums=np.array([sum(groups[k]) for k in units])
    ix=np.random.default_rng(2026).integers(0,len(units),(10000,len(units)))
    lo,hi=np.quantile(sums[ix].sum(axis=1)/sizes[ix].sum(axis=1),[.025,.975])
    return dict(n=len(cases),n_pairs=len(units),mean=float(sums.sum()/sizes.sum()),ci=[float(lo),float(hi)])


def run():
    s=build();g=read(HERE/"grades.json"); assert g["seal"]==digest(HERE/"frozen.json")
    human={r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    per={};tables={};inputs={}
    for m in MODELS:
        f=HERE/(m+".json");assert g["archives"][m]==digest(f)
        path=OUT/m/"independent_outcomes.json";inputs[m]=digest(path);primary=read(path)
        assert primary["inputs"]["grades.json"]==digest(OUT/m/"grades.json")
        ratings=primary["cases"];cases={}
        for k,x in read(f)["rows"].items():
            exp=ratings[k];row=s["rows"][k]
            is_bit=human[k]["uncomplicated"]; prop=(human[k]["meaning"]=="yes")
            r=dict(pair=row["pair"],stratum=row["stratum"],reference=exp["reference"],replicated=x["reproduces_original"],
                   route_read=exp["read"],route_full=int(exp["route_grade"]=="fully"),first=exp["first"],second=exp["second"],arms={})
            for a in ARMS:
                ans=x["arms"][a];i=g["links"][m][k][a];grade=g["scores"][i]
                r["arms"][a]=dict(id=i,grade=grade["label"],full=int(grade["label"]=="fully"),stable=grade["both_orders_agree"],
                                  binary=int(literal_bit(ans["answer"])==prop) if is_bit else None,
                                  encodes=ans["encodes"],ms=ans["ms"],chunks=ans["chunks"])
            if r["replicated"]:assert r["arms"]["aligned"]["grade"]==exp["replay_grade"]
            cases[k]=r
        per[m]=cases;groups=defaultdict(list)
        for k,r in cases.items():
            tags=["all"]
            if r["stratum"]=="probability":tags+=["probability"]
            if r["first"] in ("DETAIL","NEW") and r["second"] in ("AUDIO/DETAIL","AUDIO/NEW"):tags+=["both_need_audio"]
            for c in ("DETAIL","NEW","REUSE","UNCLEAR"):
                if (r["first"],r["second"])==(c,"AUDIO/"+c):
                    tags+=["both_"+c]
                    if c=="DETAIL":tags+=["detail_read" if r["route_read"] else "detail_skipped"]
            for tag in tags:groups[tag].append(r)
        result={}
        for group,rs in groups.items():
            for scope,selected in (("all",rs),("determinate",[r for r in rs if r["reference"]=="determinate"]),
                     ("determinate_order_stable",[r for r in rs if r["reference"]=="determinate" and all(x["stable"] for x in r["arms"].values())])):
                tab=dict(n=len(selected),replicated=sum(r["replicated"] for r in selected),arms={},aligned_minus={})
                bits=[r for r in selected if r["arms"]["aligned"]["binary"] is not None]
                for a in ARMS:
                    vals=[r["arms"][a] for r in selected]
                    tab["arms"][a]=dict(grades=dict(Counter(x["grade"] for x in vals)),full=sum(x["full"] for x in vals),reads=sum(x["encodes"] for x in vals),
                        binary_n=len(bits),binary_correct=sum(r["arms"][a]["binary"] for r in bits),mean_ms=mean(x["ms"] for x in vals) if vals else None)
                for a in ("text","donor"):
                    tab["aligned_minus"][a]=dict(full=change(selected,lambda r:r["arms"]["aligned"]["full"]-r["arms"][a]["full"]),
                        binary=change(bits,lambda r:r["arms"]["aligned"]["binary"]-r["arms"][a]["binary"]),
                        changes=sum(r["arms"]["aligned"]["id"]!=r["arms"][a]["id"] for r in selected),
                        gains=sum(r["arms"]["aligned"]["full"]>r["arms"][a]["full"] for r in selected),
                        losses=sum(r["arms"]["aligned"]["full"]<r["arms"][a]["full"] for r in selected))
                tab["aligned_minus_router"]=change(selected,lambda r:r["arms"]["aligned"]["full"]-r["route_full"])
                result[group+"/"+scope]=tab
        tables[m]=result
    write_fixed(HERE/"report.json",dict(grades=digest(HERE/"grades.json"),linked_primary=inputs,rows=per,groups=tables))


if __name__=="__main__":run()
