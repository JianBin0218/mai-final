"""Trace paired answer losses to the action taken on both order-reversed clips."""
from collections import Counter
from pathlib import Path
import csv,json
from report import D,MODELS,reply_key
from shared_gate import write_fixed
from trace_cost import digest,read


def main():
    language=read(D/"language.json")
    cases={r["id"]:r for r in language["cases"] if r["questions"]}
    scores={r["id"]:r["meaning"] for r in csv.DictReader((D/"reply_review.csv").open())}
    hashes={};models={}
    for m in MODELS:
        path=D/m/"results.json";hashes[m]=digest(path);records=read(path)["records"]
        assert {r["id"] for r in records}==set(cases)
        results={};cells=Counter()
        for r in records:
            key=r["id"];sample=cases[key]
            text=sample["questions"]["order"]["text"];arms={}
            for name in ("listen","fact"):
                byclip={}
                for v in r["rows"]:
                    if (v["kind"],v["arm"],v["seed"])!=("order",name,17):continue
                    k=reply_key(sample["history"],text,v["reply"])[0]
                    byclip[v["clip"]]=dict(id=k,label=scores[k],action=v["action"],encoded=v["encoded"],truth=v["truth"],
                                           correct=scores[k]==("yes" if v["truth"] else "no"))
                assert len(byclip)==2 and {v["truth"] for v in byclip.values()}=={True,False}
                arms[name]=byclip
            assert arms["listen"].keys()==arms["fact"].keys()
            for clip,direct in arms["listen"].items():
                actual=arms["fact"][clip]
                assert direct["truth"]==actual["truth"] and direct["encoded"] and actual["encoded"]==(actual["action"]=="read")
            actions="+".join(sorted(v["action"] for v in arms["fact"].values()))
            direct,routed=[all(x["correct"] for x in arms[g].values()) for g in ("listen","fact")]
            cells[actions,direct,routed]+=1
            results[key]=dict(room=r["room"],arms=arms)
        models[m]=dict(rows=results,cells=[dict(actions=a,direct_both=direct,routed_both=routed,n=n)
                            for (a,direct,routed),n in sorted(cells.items())])
    write_fixed(D/"failure_attribution.json",dict(inputs=dict(archives=hashes,language=digest(D/"language.json"),
                grades=digest(D/"reply_review.csv")),models=models))


if __name__=="__main__":main()
