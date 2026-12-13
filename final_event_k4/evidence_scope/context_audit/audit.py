from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from grade_packets import grade_key
from intake import OUT,CACHE
from natural_crossover.select_pairs import classify
from shared_gate import write_fixed
from trace_cost import read,digest

MODELS=("qwen","dasheng","voxtral")
LABELS={"compatible","incompatible","unclear"}


def build():
    selected={r["key"] for r in read(OUT/"complete_audit.json")["rows"] if r["domain"]=="AUDIO"}
    items={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    data=read(CACHE/"CAP.json");assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    bank={};links={};reviews={};provenance={}
    lock=read(OUT/"answer_review_locked.json");p=OUT/"answer_review_packets.jsonl"
    assert lock["packets_sha"]==digest(p)
    for r in map(json.loads,p.read_text().splitlines()):
        if r["task"]=="context":
            k=r["id"];reviews[k]=lock["labels"][k];provenance[k]={"mixed_panel":reviews[k]}
    for m in MODELS:
        folder=OUT/m;links[m]={};file=folder/"sessions.jsonl"
        assert digest(file)==read(folder/"trace_audit.json")["sessions_sha256"]
        for c in map(json.loads,file.read_text().splitlines()):
            k=c["key"]
            if k not in selected:continue
            s=items[k];t=s["turn"];orig=data[s["release_id"]];h=[[r["question"],r["answer"]] for r in orig[:t]]
            actual=c["native_prefix"];q=orig[t]["question"]
            assert [a[0] for a in actual]==[a[0] for a in h]
            ident,payload=grade_key("context",original=h,actual=actual,question=q)
            assert bank.setdefault(ident,payload)==payload
            links[m][k]=ident
        assert links[m].keys()==selected
        for cohort in ("random","reusable"):
            for r in read(folder/("prefix_transfer_"+cohort+".json"))["rows"]:
                ident=r["context_packet"];assert links[m][r["source_key"]]==ident
                rec=provenance.setdefault(ident,{})
                assert rec.setdefault("prefix_review",r["context"])==r["context"]
                reviews[ident]=r["context"]
    for ident,r in bank.items():
        label="identical" if r["original"]==r["actual"] else "global_question" if classify(r["question"]) else None
        if label:
            provenance.setdefault(ident,{})[label]="compatible"
            reviews.setdefault(ident,"compatible")
    file=HERE/"additional.csv"
    if file.exists():
        with file.open() as stream:
            for r in csv.DictReader(stream):
                ids=[k for k in bank if k.startswith(r["id"])]
                assert len(ids)==1 and r["label"] in LABELS and r["note"]
                k=ids[0];assert k not in reviews
                reviews[k]=r["label"];provenance[k]={"additional":r["label"]}
    return bank,links,reviews,provenance


def run(mode,start=0,n=12):
    bank,links,review,provenance=build()
    if mode=="inventory":
        out=dict(protocol=digest(HERE/"PROTOCOL.md"),archives={m:digest(OUT/m/"sessions.jsonl") for m in MODELS},links=links,
                unique=len(bank),initial_provenance={k:{a:b for a,b in v.items() if a!="additional"} for k,v in provenance.items() if any(a!="additional" for a in v)})
        write_fixed(HERE/"inventory.json",out)
    pending=sorted(bank.keys()-review.keys(),key=lambda k:sha256(("context-audit/"+k).encode()).digest())
    if mode=="show":
        for k in pending[start:start+n]:
            r=bank[k];print(k[:16],r["question"])
            for (q,a),(_,b) in zip(r["original"],r["actual"],strict=True):
                print(" ",q,"|",a,"|",b)
    else:
        print("unique",len(bank),"pending",len(pending),"initial disagreement",sum(len(set(x.values()))>1 for k,x in provenance.items() if k in bank))
        print("needs review by model", {m:sum(k not in review for k in v.values()) for m,v in links.items()})


if __name__=="__main__":run(sys.argv[1],*map(int,sys.argv[2:]))
