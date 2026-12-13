"""Compute paired, room-clustered scores for the held-out acoustic reversals."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

D=Path("final_event_k4/evidence_scope/order_control")
sys.path.insert(0,str(D.parent.resolve()))
from grade_packets import literal_bit
from analyze_natural import csv_out
from wording_sensitivity import classify

MODELS=("qwen","dasheng","voxtral")


def reply_key(history, question, reply):
    # Deliberately exclude the recording identity, true answer, acoustic model and routing policy.
    case=dict(history=history,question=question,reply=reply)
    key=hashlib.sha256(json.dumps(case,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return key,case


def paired_metrics(rows,branch,kind,known):
    assert len(rows)==2 and len({r["clip"] for r in rows})==2
    truth=[r["truth"] for r in rows]
    if kind=="order":
        assert set(truth)=={False,True}
    if kind=="equivalent":
        assert truth[0]==truth[1]==branch["yes"]
    if kind=="ambiguous":
        assert truth==[None,None]
    p=[literal_bit(r["reply"]) for r in rows]
    read=[r["action"]=="read" for r in rows]
    correct=[v is not None and v==g for v,g in zip(p,truth)]
    def mean(x):return sum(x)/len(x)
    metrics=dict(read=mean(read),both_read=int(all(read)),encodes=mean([r["encoded"] for r in rows]),
                 latency_ms=mean([r["ms"] for r in rows]),route_clarify=mean([r["action"]=="clarify" for r in rows]),
                 explicit=mean([v is not None for v in p]))
    # Textual clarification is separately judged even when the policy routed to replay.
    if all(k in known for k in (r["blind_reply_id"] for r in rows)):
        intents=[known[r["blind_reply_id"]] for r in rows]
        metrics["asks_for_referent"]=mean([v=="clarify" for v in intents])
        metrics["abstain_without_referent"]=mean([v=="abstain" for v in intents])
        if kind!="ambiguous":
            resolved=[None if v not in ("yes","no") else int(v=="yes") for v in intents]
            ok=[v is not None and v==g for v,g in zip(resolved,truth)]
            metrics.update(semantic=mean(ok),semantic_both=int(all(ok)))
    if kind!="ambiguous":
        metrics.update(accuracy=mean(correct),both_correct=int(all(correct)),
                       different_answers=int(None not in p and p[0]!=p[1]),
                       yes_rate=mean([v==1 for v in p]))
        if all(read):
            metrics["both_correct_given_both_read"]=int(all(correct))
    if rows[0]["arm"]!="listen":
        if kind=="equivalent":
            metrics["reference_correct"]=mean([r["ref"] in branch["ref"] for r in rows])
            metrics["sufficient_fact_used"]=mean([r["action"]=="reuse" and
                bool(set(branch["facts"]) & set(r.get("facts",[]))) for r in rows])
        elif kind=="order":
            groups=[set(v) for v in branch["refs"]]
            linked=[({r["ref"]} if r["ref"] else set()) | set(r.get("facts",[])) for r in rows]
            metrics["linked_one"]=mean([any(v & group for group in groups) for v in linked])
            metrics["linked_both"]=mean([all(v & group for group in groups) for v in linked])
            metrics["false_reuse"]=mean([r["action"]=="reuse" for r in rows])
    if kind=="order":
        metrics["correct_change"]=int(all(correct))
        yes=truth.index(True)
        metrics["directional_change"]=int(p[yes]==1)-int(p[1-yes]==1)
    return metrics


def cluster(values,records):
    rooms=defaultdict(list)
    for k in sorted(values):rooms[records[k]["room"]].append(values[k])
    if not rooms:return None
    sums=np.array([sum(v) for _,v in sorted(rooms.items())])
    ns=np.array([len(v) for _,v in sorted(rooms.items())])
    if len(rooms)==1:
        return dict(n_pairs=int(ns.sum()),rooms=1,mean=float(sums.sum()/ns.sum()),lo=None,hi=None)
    index=np.random.default_rng(2026).integers(0,len(ns),(10000,len(ns)))
    replicates=sums[index].sum(axis=1)/ns[index].sum(axis=1)
    lo,hi=np.quantile(replicates,[.025,.975])
    return dict(n_pairs=int(ns.sum()),rooms=len(ns),mean=float(sums.sum()/ns.sum()),lo=float(lo),hi=float(hi))


def main(mode="all",single=None):
    assert mode in ("all","unreviewed","one")
    if mode=="one":assert single in MODELS
    lang=json.loads((D/"language.json").read_text())
    assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in lang["files"].items())
    language={r["id"]:r for r in lang["cases"] if r["questions"]}
    wording=classify()
    assert set(language)==set(wording)
    packet={}
    root=D/"reply_review.csv"
    labels={}
    if root.exists():
        with root.open() as f:
            for r in csv.DictReader(f):
                assert r["id"] not in labels and r["meaning"] in {"clarify","yes","no","abstain","other"}
                labels[r["id"]]=r["meaning"]
    cells=defaultdict(dict)
    all_records={}
    seal=hashlib.sha256(b"".join(p.read_bytes() for p in [D/"evaluate_order.py",D/"language.json",D/"clips.json",D.parent/"frozen.json"])).hexdigest()
    for model in ([single] if single else MODELS):
        path=D/model/"results.json"
        if mode=="unreviewed" and not path.exists():
            folder=D.parents[1]/"cache/evidence_scope/order/scores"/seal/model
            records=[json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
        else:
            res=json.loads(path.read_text());records=res["records"]
            assert res["stamp"]==seal and res["model"]==model and {r["id"] for r in records}==set(language)
        assert len(records)==len({r["id"] for r in records})
        for record in records:
            assert record["stamp"]==seal and record["id"] in language
            assert record["parent"]==language[record["id"]]["parent"]
            k=record["id"];all_records[k]=record
            item=language[k]
            paired=defaultdict(list)
            for r in record["rows"]:
                kind=r["kind"];branch=item["questions"][kind]
                key,request=reply_key(item["history"],branch["text"],r["reply"])
                packet[key]=request
                paired[kind,r["arm"],r["seed"]].append(dict(r,blind_reply_id=key))
            for (kind,arm,seed),rs in paired.items():
                for metric,v in paired_metrics(rs,item["questions"][kind],kind,labels).items():
                    cells[model,kind,arm,seed,metric][k]=v
                    if kind=="order" and metric in ("both_correct","semantic_both","both_read"):
                        for group in ("onset_word","onset_robust","frame_robust"):
                            if wording[k][group]:
                                cells[model,kind,arm,seed,metric+"_"+group][k]=v
    random_order=sorted(packet,key=lambda k:hashlib.sha256(("order-answer/"+k).encode()).hexdigest())
    if mode=="unreviewed":
        for k in random_order:
            if k not in labels:print(json.dumps(dict(id=k,**packet[k]),ensure_ascii=False))
        return
    if mode=="one":assert packet.keys()<=labels.keys()
    else:assert labels.keys()==packet.keys()
    suffix="_"+single if single else ""
    (D/("blind_replies"+suffix+".jsonl")).write_text("".join(json.dumps(dict(id=k,**packet[k]),ensure_ascii=False)+"\n" for k in random_order))
    for (m,k,a,s,metric),v in list(cells.items()):
        if a!="frozen" or s!=17:
            continue
        cohorts=[cells.get((m,k,a,seed,metric),{}) for seed in (17,23,41)]
        common=set.intersection(*map(set,cohorts))
        if common:
            cells[m,k,a,"mean",metric]={i:sum(x[i] for x in cohorts)/3 for i in common}
    summary=[];comparisons=[]
    for (m,k,a,s,metric),v in cells.items():
        result=cluster(v,all_records)
        summary.append(dict(model=m,branch=k,arm=a,seed=s,metric=metric,**result))
        for base in (("listen","topic","frozen") if a=="fact" else ("listen",) if a!="listen" else ()):
            bs="mean" if base=="frozen" and metric!="latency_ms" else 17
            ref=cells.get((m,k,base,bs,metric),{})
            common=set(ref)&set(v)
            if not common:continue
            paired={i:v[i]-ref[i] for i in common}
            comparisons.append(dict(model=m,branch=k,arm=a,seed=s,metric=metric,base=base,base_seed=bs,
                                    **cluster(paired,all_records)))
    for name,rows in (("paired_summary",summary),("paired_contrasts",comparisons)):
        if mode=="all":
            for model in MODELS:
                previous=D/f"{name}_{model}.csv"
                if previous.exists():
                    with previous.open() as f:verified=list(csv.DictReader(f))
                    now=[{k:("" if v is None else str(v)) for k,v in row.items()} for row in rows if row["model"]==model]
                    assert len(now)==len(verified)
                    for computed, saved in zip(now,verified,strict=True):
                        assert computed.keys()==saved.keys()
                        for field,value in computed.items():
                            prior=saved[field]
                            if field in ("mean","lo","hi") and prior and value:
                                # Older room sums followed unordered set iteration for paired differences.
                                assert math.isclose(float(value),float(prior),rel_tol=0,abs_tol=1e-10)
                            else:
                                assert value==prior
        csv_out(D/(name+suffix+".csv"),rows)
    print("Source pairs",len(all_records),"unique blinded response judgments",len(packet),"reviewed",len(labels))


if __name__=="__main__":
    main(*sys.argv[1:])
