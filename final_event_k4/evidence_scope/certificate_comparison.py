"""Matched changes against both measured comparator policies on the original acoustic questions."""
from collections import Counter, defaultdict
from statistics import mean

from certificate_reader import OUT, MODELS, read, digest, write_fixed, ci


def compare():
    file=OUT/"certificate_reader.json";data=read(file)
    results={}
    for model in MODELS:
        path=OUT/model/"changed_reply_semantics.json";base=read(path)
        assert base["input_sha"]==data["sessions"][model]
        by_key={}
        for b in base["cases"]:
            k=b["key"];r=data["cases"][k]
            assert r["domain"]=="AUDIO" and r["route"]==b["route"]
            diff=0
            if r["hit"]:
                grades=[data["scores"][r["ids"][tag]] for tag in ("cert",model)]
                diff=int(grades[0]=="fully")-int(grades[1]=="fully")
                if not b["same"]:assert grades[1]==b["replay_grade"]
            d=diff-b["full_credit_change"]
            assert d in (-1,0,1)
            by_key[k]=dict(delta=d,versus_replay=diff,change_reads=int(not r["hit"])-int(b["action"]=="read"),
                           old_skip=b["action"]=="reuse", new_skip=r["hit"],stratum=r["stratum"])
        groups={}
        for scope,rows in (("all",list(by_key.values())),("probability",[r for r in by_key.values() if r["stratum"]=="probability"])):
            strata=defaultdict(list);trans=Counter()
            for r in rows:
                strata[r["stratum"]].append(r["delta"])
                trans[r["old_skip"],r["new_skip"]]+=1
            groups[scope]=dict(n=len(rows),gained=sum(r["delta"]==1 for r in rows),lost=sum(r["delta"]==-1 for r in rows),
                               delta=mean(r["delta"] for r in rows),interval=list(map(float,ci(strata))),
                               extra_reads=sum(r["change_reads"] for r in rows),
                               transitions=[dict(old_skip=a,new_skip=b,n=n) for (a,b),n in sorted(trans.items())])
        results[model]=dict(changed_reply_sha=digest(path),groups=groups,rows=by_key)
    write_fixed(OUT/"certificate_reader_comparisons.json",dict(source=digest(file),models=results))
    for m,r in results.items():print(m,r["groups"]["all"])


if __name__=="__main__":compare()
