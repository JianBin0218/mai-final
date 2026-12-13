"""Witness for a substitute recording's answer when its own observer addressed that property."""
from collections import Counter
import csv
import json
import sys

from study import HERE, OUT, CACHE, MODELS, build, read, digest, write_fixed, hashed
sys.path.append(str(OUT/"natural_crossover"))
from select_pairs import classify
from grade_packets import literal_bit


def candidates():
    seal=build()
    source=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==seal["source"]
    originals={r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    bank={}; cases={}
    for k,v in sorted(seal["rows"].items()):
        q=source[v["release"]][v["turn"]]["question"]
        prop=classify(q)
        if not (originals[k]["uncomplicated"] and prop):
            continue
        donor=seal["rows"][v["donor"]]
        matches=[]
        for t in source[donor["release"]]:
            if classify(t["question"])!=prop:
                continue
            exchange=[t["question"], t["answer"]]
            key=hashed(json.dumps(exchange,ensure_ascii=False))
            assert bank.setdefault(key,exchange)==exchange
            matches.append(dict(turn=t["qa_id"],packet=key))
        cases[k]=dict(pair=v["pair"],donor=v["donor"],question=q,prop=prop,original=originals[k]["meaning"],matches=matches)
    return bank,cases


def run(mode):
    bank,cases=candidates()
    if mode=="pack":
        write_fixed(HERE/"donor_packets.json",dict(protocol=digest(HERE/"DONOR.md"),seal=digest(HERE/"frozen.json"),packets=bank))
        for i,(k,v) in enumerate(sorted(bank.items()),1):print(i,*v,sep=" | ")
        return
    blinded=read(HERE/"donor_packets.json")
    assert blinded["packets"]==bank and blinded["protocol"]==digest(HERE/"DONOR.md")
    with (HERE/"donor_review.csv").open() as f:labels=list(csv.DictReader(f))
    grades={x["id"]:x["meaning"] for x in labels}
    assert len(grades)==len(labels) and grades.keys()==bank.keys() and set(grades.values())<={"yes","no","unclear"}
    for r in cases.values():
        answers={grades[x["packet"]] for x in r["matches"]}
        r["other"]=next(iter(answers)) if len(answers)==1 else None
        r["group"]="missing" if not answers else "indeterminate" if r["other"] not in ("yes","no") else "same" if r["other"]==r["original"] else "opposite"
    verified=dict(packets=digest(HERE/"donor_packets.json"),review=digest(HERE/"donor_review.csv"),cases=cases,
                  groups=dict(Counter(c["group"] for c in cases.values())))
    if mode=="verify":
        write_fixed(HERE/"donor_witnesses.json",verified)
        print(verified["groups"])
        return
    assert mode=="results" and verified==read(HERE/"donor_witnesses.json")
    results={};raw={}
    for model in MODELS:
        archive=read(HERE/(model+".json"));assert archive["seal"]==blinded["seal"]
        counts=Counter()
        for k,r in cases.items():
            if r["group"] not in ("same","opposite"):
                continue
            row=archive["rows"][k]
            words={a:row["arms"][a]["answer"] for a in ("aligned","donor")}
            a,b=map(literal_bit,(words["aligned"],words["donor"]))
            known=a is not None and b is not None
            success=(a==(r["original"]=="yes") and b==(r["other"]=="yes"))
            flip="correct_flip" if known and a!=b and success else "wrong_flip" if known and a!=b else "no_definite_flip"
            raw[model,k]=dict(group=r["group"],pair=r["pair"],answers=words,both_correct=success,flip=flip)
            counts[r["group"]+"/n"]+=1
            counts[r["group"]+"/both_correct"]+=int(success)
            if r["group"]=="opposite":counts["opposite/"+flip]+=1
        results[model]=dict(counts)
    write_fixed(HERE/"donor_observer_results.json",dict(witness=digest(HERE/"donor_witnesses.json"),
        archives={m:digest(HERE/(m+".json")) for m in MODELS},counts=results,
        unique_pairs={g:len({r["pair"] for r in cases.values() if r["group"]==g}) for g in ("same","opposite")},
        rows=[dict(model=m,key=k,**v) for (m,k),v in raw.items()]))


if __name__=="__main__":run(sys.argv[1])
