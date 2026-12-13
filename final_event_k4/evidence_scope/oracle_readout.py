"""Separate candidate retrieval, action selection and answer generation on prefix-certified repeats."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json

from grade_packets import literal_bit
from intake import CACHE, OUT


def load(name):
    return json.loads((OUT/name).read_text())


def code(k, reply):
    return hashlib.sha256(json.dumps([k,reply],ensure_ascii=False).encode()).hexdigest()


def infer():
    import torch
    from fact_reader import FactReader
    torch.set_num_threads(2)
    model = FactReader("cpu")
    components = {r["key"]:r for r in load("components_test.json")["rows"]}
    index = {r["key"]:r for r in load("sample.json")["samples"] if r["split"]=="test"}
    source = json.loads((CACHE/"CAP.json").read_text())
    archive = []
    for r in load("complete_audit.json")["rows"]:
        if r["domain"]!="AUDIO" or r["action"]!="REUSE":
            continue
        k = r["key"]
        sample = index[k]
        turns = source[sample["release_id"]]
        history = [(a["question"],a["answer"]) for a in turns[:sample["turn"]]]
        q = turns[sample["turn"]]["question"]
        facts = sorted(e["row"] for e in r["evidence"])
        assert all(1<=i<=len(history) for i in facts)
        assert all(history[e["row"]-1][1]==e["quote"] for e in r["evidence"])
        comp = components[k]
        retrieved = [c for c in comp["observed"]["candidates"] if len(c["facts"])==1]
        ranked = [c["ref"] for c in sorted(retrieved,key=lambda c:-c["rank"])]
        decision = comp["decisions"]["full"]
        tagged = {"opening":[1],"rank1":ranked[:1],"rank2":sorted(ranked),"oracle":facts}
        response = {}
        for tag, chosen in tagged.items():
            signature = tuple(chosen)
            if signature not in response:
                response[signature] = model.answer([history[i-1] for i in chosen],q)
        outputs = {tag:response[tuple(chosen)] for tag,chosen in tagged.items()}
        outputs["oracle_verbatim"] = " ".join(history[i-1][1] for i in facts)
        archive.append(dict(key=k,form=r["form"],support=facts,top=ranked,action=decision["action"],
                            selected=decision.get("facts",[]),answers=outputs))
    store = OUT/"oracle_readout.json"
    payload=dict(scope="Post-audit diagnostic, identical frozen FLAN readout. Oracle support gets no current target reply.",
                 rows=archive)
    if store.exists():
        assert load(store.name)==payload
    else:
        store.write_text(json.dumps(payload,indent=2)+"\n")


def bank():
    results=load("oracle_readout.json")["rows"]
    index={r["key"]:r for r in load("sample.json")["samples"] if r["split"]=="test"}
    source=json.loads((CACHE/"CAP.json").read_text())
    items={}
    for r in results:
        k=r["key"]; s=index[k]; t=source[s["release_id"]][s["turn"]]
        for reply in r["answers"].values():
            identity=code(k,reply)[:16]
            pair=(k,t["question"],t["answer"],reply)
            assert identity not in items or items[identity]==pair
            items[identity]=pair
    return dict(sorted(items.items()))


def summarize():
    rows=load("oracle_readout.json")["rows"]
    ratings=list(csv.DictReader((OUT/"oracle_reply_review.csv").open()))
    by={r["id"]:r["grade"] for r in ratings}
    assert len(by)==len(ratings) and set(by)==set(bank())
    assert set(by.values())<={"fully","partial","incorrect","ungradable","nonanswer"}
    meaning={r["key"]:r for r in load("complete_source_audit.json")["rows"]}
    stages=Counter();counts=defaultdict(Counter)
    paired=defaultdict(Counter)
    for r in rows:
        k=r["key"]; gold=set(r["support"]); m=meaning[k]
        rank1=gold<=set(r["top"][:1]); rank2=gold<=set(r["top"])
        selected=r["action"]=="reuse" and gold<=set(r["selected"])
        stages.update(dict(repeats=1,rank1_covered=int(rank1),rank2_covered=int(rank2),selected=int(selected)))
        assert not selected or rank2
        for tag,reply in r["answers"].items():
            grade=by[code(k,reply)[:16]]
            for cohort in ["all",m["history_agreement"],"rank2_hit" if rank2 else "rank2_miss"]:
                c=counts[tag+"/"+cohort]
                c["n"]+=1;c[grade]+=1
                if m["uncomplicated"]:
                    c["binary_n"]+=1
                    bit=literal_bit(reply)
                    c["literal_correct"]+=bit==int(m["meaning"]=="yes")
                    c["literal_missing"]+=bit is None
                    c["literal_opposite"]+=bit is not None and bit!=int(m["meaning"]=="yes")
            oracle_full=by[code(k,r["answers"]["oracle"])[:16]]=="fully"
            other_full=grade=="fully"
            paired[tag]["oracle_only"]+=oracle_full and not other_full
            paired[tag]["other_only"]+=other_full and not oracle_full
            paired[tag]["both"]+=oracle_full and other_full
            paired[tag]["neither"]+=not oracle_full and not other_full
    out=dict(stages=stages,by_method=counts,paired_full=paired,
             reviewed_unique=len(by),reviewer="Codex; blinded to method, selected support, route and source key")
    (OUT/"oracle_readout_summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(dict(stages))
    for k,v in counts.items():
        if k.endswith("/all"): print(k,dict(v))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["infer","show","summarize"])
    p.add_argument("start",nargs="?",type=int,default=0)
    p.add_argument("stop",nargs="?",type=int,default=1000)
    a=p.parse_args()
    if a.command=="infer":infer()
    elif a.command=="summarize":summarize()
    else:
        for identity,(_,q,ref,response) in list(bank().items())[a.start:a.stop]:
            print(identity,"Q:",q,"| Human:",ref,"| Response:",response)
