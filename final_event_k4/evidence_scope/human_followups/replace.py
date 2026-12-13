from collections import Counter
from pathlib import Path
import sys
import torch

from followups import HERE,OUT,CACHE,read,digest,write_fixed
from observed_followups import votes
from actions import decide
from fact_reader import FactReader


def main():
    torch.set_num_threads(2)
    protocol=HERE/"REPLACEMENT.md"; original=HERE/"sample.json"; sample=read(original)
    labels=votes("next_review.csv");raw=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==sample["screen_sources"][str(CACHE/"CAP.json")]
    frozen=read(OUT/"frozen.json")
    assert all(digest(Path(p))==h for p,h in frozen["files"].items())
    cfg=read(OUT/"settings.json")
    model=FactReader("cpu");cases={}
    for pair in sample["pairs"]:
        for a,b in (pair["keys"],list(reversed(pair["keys"]))):
            r,other=(sample["cases"][k] for k in (a,b))
            turns=raw[r["release"]];i=r["turn"]
            peer=raw[other["release"]][other["turn"]]
            front=[(t["question"],t["answer"]) for t in turns[:i]]
            previous=turns[i];q=turns[i+1]["question"]
            alternatives={"original":previous["answer"],"opening":r["opening"],"other_reply":peer["answer"],"other_opening":other["opening"]}
            res={};results={}
            for condition,text in alternatives.items():
                if text not in res:
                    hist=[*front,(previous["question"],text)]
                    res[text]=decide("fact",hist,q,None,None,17,model,cfg)
                results[condition]=res[text]
            cases[a]=dict(group=pair["group"],next_class=labels[a]["followup"],other=b,
                    prior_turn=i+1,question=q,variants=alternatives,results=results)
    assert set(cases)==set(sample["cases"])
    groups={}
    for group in ("all","detail"):
        selected=[r for r in cases.values() if group=="all" or r["next_class"]=="detail"]
        tab={}
        for condition in ("original","opening","other_reply","other_opening"):
            transitions=Counter((r["results"]["original"]["action"],r["results"][condition]["action"]) for r in selected)
            cited_changed=sum(r["prior_turn"] in r["results"][condition].get("facts",[]) for r in selected)
            tab[condition]=dict(transitions=[dict(old=x,new=y,n=n) for (x,y),n in sorted(transitions.items())],
                cited_immediate_reply=cited_changed)
        groups[group]=dict(n=len(selected),conditions=tab)
    obj=dict(protocol=digest(protocol),selection=digest(original),decisions=digest(OUT/"settings.json"),
        next_labels=digest(HERE/"next_review.csv"),source=digest(OUT/"frozen.json"),cases=cases,groups=groups)
    write_fixed(HERE/"replacement.json",obj)
    print(groups)


if __name__=="__main__":main()
