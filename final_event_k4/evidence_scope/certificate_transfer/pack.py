"""Prepare method-masked semantic review packets on certificate hits and verify direct replay links."""
from hashlib import sha256
import csv,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from intake import CACHE,OUT
from trace_cost import read,digest
from shared_gate import write_fixed


def packets():
    scores=read(HERE/"outputs.json");spec=read(HERE/"manifest.json")
    assert scores["manifest"]==digest(HERE/"manifest.json")
    original=read(OUT/"human_followups/sample.json")
    assert digest(CACHE/"CAP.json")==original["screen_sources"][str(CACHE/"CAP.json")]
    dialogs=read(CACHE/"CAP.json")
    old={r["id"]:r["meaning"] for r in csv.DictReader((OUT/"order_control/reply_review.csv").open())}
    pack={};links={}
    for key,i in spec["links"].items():
        sample=spec["packets"][i];q=sample["question"]
        for name,data in scores["conditions"].items():
            if i not in data["rows"]:continue
            rated=data["rows"][i]
            if not rated["hit"]:continue
            reply=rated["result"]["labels"]["answer"]
            if key.startswith("order/"):
                history=[[r["question"],r["answer"]] for r in sample["history"]]
                p=dict(history=history,question=q,reply=reply)
                fmt="meaning"
            else:
                case=original["cases"][key.split("/")[1]]
                t=dialogs[case["release"]][case["turn"]+1]
                assert t["question"]==q
                p=dict(history=sample["history"],question=q,reference=t["answer"],candidate=reply)
                fmt="full"
            h=sha256(json.dumps(p,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            assert pack.setdefault(h,dict(task=fmt,**p))==dict(task=fmt,**p)
            links[key+"/"+name]=h
    known={k:v for k,v in old.items() if k in pack}
    p=HERE/"reviews.csv"
    if p.exists():
        for r in csv.DictReader(p.open()):
            k=r["id"]
            assert k in pack and k not in known
            allowed=("yes","no","abstain","clarify","other") if pack[k]["task"]=="meaning" else ("fully","partial","contradicts","nonanswer","ungradable")
            assert r["grade"] in allowed
            known[k]=r["grade"]
    pending=sorted(pack.keys()-known.keys(),key=lambda k:sha256(("transfer/"+k).encode()).digest())
    target=HERE/"review_packets.json"
    write_fixed(target,dict(archive=digest(HERE/"outputs.json"), links=links,packets=pack))
    print(len(pending),"unreviewed")
    for k in pending:print(k,json.dumps(pack[k],ensure_ascii=False))
    return known


if __name__=="__main__":packets()
