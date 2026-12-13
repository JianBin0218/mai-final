"""A post-hoc audio-replay fallback using frozen history-only evidence certificates."""
from collections import Counter, defaultdict
import csv
import json
import sys
from statistics import mean

from component_contrasts import ci
from grade_packets import grade_key, literal_bit
from intake import OUT, CACHE
from shared_gate import write_fixed
from trace_cost import digest, read
from witness import format_case
from hashlib import sha256

MODELS=("qwen","dasheng","voxtral")


def packets():
    items={s["key"]:s for s in read(OUT/"sample.json")["samples"] if s["split"]=="test"}
    labs={r["key"]:r for r in read(OUT/"complete_audit.json")["rows"]}
    observed={r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    raw=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    ratings={r["key"]:r for r in read(OUT/"structured_test.json")["rows"]}
    outputs={};hashes={}
    for m in MODELS:
        p=OUT/m/"sessions.jsonl";hashes[m]=digest(p)
        assert hashes[m]==read(OUT/m/"trace_audit.json")["sessions_sha256"]
        outputs[m]={b["key"]:next(r["reply"] for r in b["rows"] if
                    (r["history"],r["arm"],r["seed"])==("human","listen",17)) for b in map(json.loads,p.read_text().splitlines())}
        assert outputs[m].keys()==ratings.keys()==items.keys()==labs.keys()
    bank={};records={}
    for k,s in items.items():
        rating=ratings[k];cert=rating["labels"];lab=labs[k]
        hist=raw[s["release_id"]][:s["turn"]];t=raw[s["release_id"]][s["turn"]];q=t["question"]
        assert rating["input_sha256"]==sha256(format_case(hist,q).encode()).hexdigest()
        hit=bool(cert and cert["route"]=="REUSE")
        c=dict(stratum=s["stratum"],domain=lab["domain"],route=lab["action"],hit=hit)
        records[k]=c
        if not hit:continue
        assert cert["quote_check"]["label"]=="yes" and cert["evidence"] and cert["answer"].strip()
        for e in cert["evidence"]:assert e["quote"]==hist[e["row"]-1]["answer"]
        c["facts"]=[e["row"] for e in cert["evidence"]]
        if k not in observed:continue
        c["covers_primary_proof"]=lab["action"]=="REUSE" and {e["row"] for e in lab["evidence"]}<=set(c["facts"])
        previous=[[h["question"],h["answer"]] for h in hist]
        c["ids"]={};c["literal"]={}
        for tag,answer in [("cert",cert["answer"])]+[(m,outputs[m][k]) for m in MODELS]:
            id_,value=grade_key("answer",history=previous,question=q,reference=t["answer"],response=answer)
            assert bank.setdefault(id_,value)==value
            c["ids"][tag]=id_
            if observed[k]["uncomplicated"]:
                c["literal"][tag]=int(literal_bit(answer)==int(observed[k]["meaning"]=="yes"))
    return records,bank,hashes


def reviewed(bank):
    grades={}
    paths=[OUT/"changed_reply_review.csv",OUT/"answer_review.csv",OUT/"certificate_answer_review.csv"]
    for p in paths:
        if not p.exists():continue
        for r in csv.DictReader(p.open()):
            short=r["id"]
            for k in bank:
                if k.startswith(short):
                    g=r.get("grade",r.get("label"))
                    if k in grades and grades[k]!=g:
                        # Prefer the existing direct changed-answer review to the general panel.
                        assert p.name=="answer_review.csv";continue
                    grades[k]=g
    return grades


def main(mode):
    records,bank,hashes=packets();scores=reviewed(bank)
    missing=sorted(set(bank)-set(scores),key=lambda k:sha256(("cert/"+k).encode()).digest())
    if mode=="show":
        for k in missing:
            r=bank[k];print(k[:18],r["question"],r["reference"],r["response"],sep=" | ")
        return
    assert not missing
    groups={}
    for cohort,selected in (("all",list(records)),("audio",[k for k,r in records.items() if r["domain"]=="AUDIO"]),
                  ("random_audio",[k for k,r in records.items() if r["domain"]=="AUDIO" and r["stratum"]=="probability"])):
        hits=[records[k] for k in selected if records[k]["hit"]]
        summary=dict(n=len(selected),hits=len(hits),reads=len(selected)-len(hits))
        if cohort!="all":
            summary["routes"]=dict(Counter(h["route"] for h in hits))
            summary["covers_primary_proof"]=sum(h["covers_primary_proof"] for h in hits)
            models={}
            for m in MODELS:
                strata=defaultdict(list);counts=Counter()
                for k in selected:
                    x=records[k];d=0
                    if x["hit"]:
                        a,b=[scores[x["ids"][tag]] for tag in ("cert",m)]
                        counts["cert_fully"]+=a=="fully"; counts["replay_fully_on_hits"]+=b=="fully"
                        d=int(a=="fully")-int(b=="fully")
                        if x["literal"]:
                            counts["literal_n_on_hits"]+=1
                            counts["literal_delta"]+=x["literal"]["cert"]-x["literal"][m]
                    strata[x["stratum"]].append(d)
                    counts["gained"]+=d==1;counts["lost"]+=d==-1
                values=[v for vs in strata.values() for v in vs]
                models[m]=dict(**counts, delta=mean(values),interval=list(map(float,ci(strata))))
            summary["models"]=models
        groups[cohort]=summary
    write_fixed(OUT/"certificate_reader.json",dict(protocol=digest(OUT/"CERTIFICATE_READER.md"),ratings=digest(OUT/"structured_test.json"),
        labels=digest(OUT/"complete_audit.json"),sessions=hashes,scores=scores,groups=groups,cases=records))
    print(groups)


if __name__=="__main__":main(sys.argv[1])
