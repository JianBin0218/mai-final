"""Pair full-answer grades with locked property judgments under each prefix condition."""
from collections import Counter,defaultdict
from statistics import mean
import sys

from full_answers import HERE,MODELS,digest,read,write_fixed,build
from component_contrasts import ci

FULL=("fully","partial","contradicts","ungradable","nonanswer")


def cell(trace,ids,method,scores,property_reviews):
    score=scores[ids["answers"][method]]
    grade=score["label"]
    assert grade in FULL
    returned=trace["finals"][method]
    prop=property_reviews[returned["answer"]]["grade"]
    return dict(full=int(grade=="fully"),property_agreement=int(prop=="agrees"),
                both_orders_agree=int(score["both_orders_agree"]),read=returned["encoded"],
                full_grade=grade,property_grade=prop)


def summary(keys,method,cases):
    if not keys:return dict(n=0)
    variants=[f"frozen/{s}" for s in (17,23,41)] if method=="frozen/mean" else [method]
    changes=defaultdict(list);by_cond={};deltas=[]
    for cond in ("brief","detail"):
        grades=Counter();cross=Counter();order=0;property_total=0;read_total=0
        for k in keys:
            for name in variants:
                c=cases[k][cond][name]
                grades[c["full_grade"]]+=1
                cross[c["full_grade"],c["property_grade"]]+=1
                order+=c["both_orders_agree"];property_total+=c["property_agreement"];read_total+=c["read"]
        z=len(variants)
        by_cond[cond]=dict(grades={g:grades[g]/z for g in FULL},option_order_agreement=order/z,
             property_agrees=property_total/z,reads=read_total/z,
             cross_tab=[dict(full=f,property=p,n=n/z) for (f,p),n in sorted(cross.items())])
    for k in keys:
        d=mean(cases[k]["detail"][a]["full"]-cases[k]["brief"][a]["full"] for a in variants)
        deltas.append(d);changes[cases[k]["stratum"]].append(d)
    return dict(n=len(keys),conditions=by_cond,paired_mean=mean(deltas),paired_interval=list(map(float,ci(changes))),
                sources_with_positive_delta=sum(d>0 for d in deltas),sources_with_negative_delta=sum(d<0 for d in deltas))


def run(model):
    file=HERE/"full_grades.json";data=read(file);scores=data["scores"]
    bank,links=build([model]);assert links[model]==data["links"][model] and set(bank)<=set(scores)
    for i,p in bank.items():
        assert scores[i]["task"]==p["task"] and scores[i]["id"]==i
    manual=HERE/(model+"_report.json")
    m=read(manual);assert data["archives"][model]==m["archive"]==digest(HERE/(model+".json"))
    cases={}
    for k,pair in links[model].items():
        observer=scores[pair["reference"]]["label"]
        sample=m["cases"][k];c=dict(stratum=sample["stratum"],observer=observer,context={})
        for cond,ids in pair["conditions"].items():
            c["context"][cond]=scores[ids["context"]]["label"]
            trace=sample["arms"][cond]
            assert set(trace["finals"])==set(ids["answers"])
            c[cond]={a:cell(trace,ids,a,scores,m["labels"]["answer"]) for a in ids["answers"]}
        cases[k]=c
    cohorts={}
    for name,keys in read(HERE/"frozen.json")["cohorts"].items():
        matched=[k for k in keys if cases[k]["observer"]=="determinate" and
                 all(x=="compatible" for x in cases[k]["context"].values())]
        groups={}
        methods=[*cases[keys[0]]["brief"],"frozen/mean"]
        for tag,selection in (("all",keys),("determinate_both_compatible",matched)):
            groups[tag]=dict(keys=selection,methods={a:summary(selection,a,cases) for a in methods})
        cohorts[name]=groups
    write_fixed(HERE/(model+"_full_summary.json"),dict(grades_sha=digest(file),manual_sha=digest(manual),rows=cases,cohorts=cohorts))


if __name__=="__main__":
    for model in MODELS if len(sys.argv)==1 else sys.argv[1:]:
        assert model in MODELS
        run(model)
