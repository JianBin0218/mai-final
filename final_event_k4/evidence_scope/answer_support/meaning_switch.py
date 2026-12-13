"""Score correct cache reuse under witness removal by the meaning of each response."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from cache_meaning import packets,read,digest,fixed


def main(mode):
    bank,rows,lab=packets()
    eligible={r["key"] for r in read(D/"prefix_audit.json")["records"] if r["domain"]=="audio" and r["form"]=="binary"}
    manifest=read(D/"references.json");edits=manifest["edited"]
    strict={k for k,r in edits.items() if r["hidden"]=="requires_read" and r["control"]=="supported"}
    meanings={};idmap={}
    for r in rows:
        if r["key"] not in eligible:continue
        v=bank[r["id"]];p=[v["question"],v["response"]]
        key=hashlib.sha256(json.dumps(p).encode()).hexdigest()[:14]
        assert key not in meanings or meanings[key]==p
        meanings[key]=p;idmap[r["id"]]=key
    if mode=="show":
        for k,(q,a) in sorted(meanings.items()):print(k,q,a,sep=" | ")
        return
    with (D/"answer_bits.csv").open() as f: bits={v["id"]:v["meaning"] for v in csv.DictReader(f)}
    assert set(bits)==set(meanings) and set(bits.values())<={"yes","no","unclear"}
    policy={r["key"]:r["conditions"] for r in read(D/"policy_test.json")["rows"]}
    join={(r["key"],r["arm"],r["condition"]):r for r in rows}
    arms=list(next(iter(policy.values()))["intact"]["methods"]);result={}
    for arm in arms:
        summary=Counter();details=[]
        for k in sorted(eligible):
            y=manifest["targets"][k]["meaning"];ds=policy[k]
            def meaning(cond):
                r=join.get((k,arm,cond))
                return bits[idmap[r["id"]]] if r else None
            def warranted(cond):
                r=ds[cond]["methods"][arm];facts=set(r.get("facts",[]))
                return meaning(cond)==lab[k]["bit"] and any(set(p)<=facts for p in lab[k]["proofs"])
            pred=meaning("intact");hit=pred is not None
            summary["reuses"]+=hit;summary["hits_with_clear_source"]+=hit and y in ("yes","no")
            summary["correct_on_clear_source"]+=hit and y in ("yes","no") and pred==y
            summary["warranted_correct_intact"]+=warranted("intact");summary["total"]+=1
            if k not in strict:continue
            gone=ds["witness"]["methods"][arm]["action"]=="read"
            exact=bool(warranted("intact") and warranted("control") and gone)
            summary["specific_switch"]+=exact;summary["strict"]+=1
            details.append(dict(key=k,intact=pred,removed=meaning("witness"),control=meaning("control"),specific=exact))
        result[arm]=dict(counts=summary,paired=details)
    fixed(D/"semantic_switch.json",dict(inputs={s:digest(D/s) for s in ("answer_bits.csv","references.json","policy_test.json","prefix_audit.json")},arms=result))
    for k,r in result.items():print(k,dict(r["counts"]))
if __name__=="__main__":main(sys.argv[1])
