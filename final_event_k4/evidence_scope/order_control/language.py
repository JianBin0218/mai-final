"""Show draft wording to the blind reviewer and seal verbatim selections before evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

D=Path("final_event_k4/evidence_scope/order_control")
DIRECTIONS=("equivalent","order","ambiguous")


def parse(raw):
    for i,c in enumerate(raw):
        if c!="{":
            continue
        try:
            obj,_=json.JSONDecoder().raw_decode(raw[i:])
            history=obj["history"]
            if not 2<=len(history)<=5:
                continue
            if not all(isinstance(pair,list) and len(pair)==2 and all(isinstance(s,str) and s.strip() for s in pair)
                       for pair in history):
                continue
            if not all(isinstance(obj[k],str) and obj[k].strip() for k in DIRECTIONS):
                continue
            return obj
        except (ValueError,KeyError,TypeError):
            continue
    return None


def main(args):
    briefs=json.loads((D/"briefs.json").read_text())
    drafts=json.loads((D/"phrase_drafts.json").read_text())
    if args.command=="show":
        for brief in briefs[args.first:args.last]:
            k=brief["id"]
            print(k,brief["terms"],"focus",brief["focus"],"positive",brief["positive"],"order",brief["left"],"before",brief["right"])
            for i,raw in enumerate(drafts[k]["raw"]):
                obj=parse(raw)
                if obj is None:
                    print(i,"unparseable",raw[:160])
                    continue
                print(i,obj["history"])
                print([obj[q] for q in DIRECTIONS])
        return
    with (D/"review.csv").open() as f:
        reviews={r["id"]:r for r in csv.DictReader(f)}
    links=json.loads((D/"linkage.json").read_text())
    assert len(reviews)==len(links)==len(briefs)==len(drafts)
    assert set(links)==set(reviews)==set(drafts)
    cases=[]
    for b in briefs:
        k=b["id"];r=reviews[k]
        assert r["note"].strip()
        item=dict(id=k,parent=links[k],note=r["note"],questions={})
        if r["choice"]!="drop":
            index=int(r["choice"])
            obj=parse(drafts[k]["raw"][index]);assert obj is not None
            item.update(history=obj["history"],choice=index)
            for key in DIRECTIONS:
                src=r[key]
                if src=="drop":
                    continue
                branch=dict(text=obj[key])
                if key=="equivalent":
                    # One or more earlier answers must materially establish this fact.
                    facts=sorted(set(map(int,src.split("+"))))
                    assert all(1<=i<=len(obj["history"]) for i in facts)
                    branch.update(yes=b["positive"],facts=facts,ref=facts)
                elif key=="order":
                    refs=[list(map(int,x.split("+"))) for x in src.split("/")]
                    assert len(refs)==2 and all(1<=i<=len(obj["history"]) for group in refs for i in group)
                    branch.update(a_before_b_if_yes=(b["left"]==b["terms"][0]),refs=refs)
                else:
                    alternatives=src.split("/")
                    assert len(alternatives)==2 and all(z.strip() for z in alternatives)
                    branch.update(alternatives=alternatives)
                item["questions"][key]=branch
            assert "order" in item["questions"]
        cases.append(item)
    files=[D/n for n in ("LANGUAGE.md","author.py","pairs.json","briefs.json","linkage.json","phrase_drafts.json","phrase_writer.py","gemma_schema_pilot.json",
                          "review.csv","language.py","evaluate_order.py")]
    record=dict(files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},cases=cases)
    path=D/"language.json"
    if path.exists():
        assert json.loads(path.read_text())==record
    else:
        path.write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n")
    print("Frozen",len(cases),"candidate conversations;",sum(bool(x["questions"]) for x in cases),"retained")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["show","seal"])
    p.add_argument("first",nargs="?",type=int,default=0)
    p.add_argument("last",nargs="?",type=int,default=26)
    main(p.parse_args())
