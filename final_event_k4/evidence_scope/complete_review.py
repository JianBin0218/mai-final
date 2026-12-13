"""Extend the original blind reading to all sampled human prefixes, without acoustic predictions."""
import argparse
import csv
from hashlib import sha256
import json
from intake import CACHE, OUT
from sample import rank


def run(args):
    sample={r["key"]:r for r in json.loads((OUT/"sample.json").read_text())["samples"] if r["split"]=="test"}
    initial={r["key"]:r for file in ("review_audit_test.json","random_audit.json")
             for r in json.loads((OUT/file).read_text())["rows"]}
    todo=sorted(set(sample)-set(initial),key=lambda k:rank("complete-audit/"+k))
    assert len(todo)==228
    source=json.loads((CACHE/"CAP.json").read_text())
    if args.command=="show":
        for k in todo[args.first:args.last]:
            s=sample[k];dialog=source[s["release_id"]]
            print("\n"+k)
            for i,v in enumerate(dialog[:s["turn"]],1):print(f"{i}. {v['question']} / {v['answer']}")
            print("Q>",dialog[s["turn"]]["question"])
        return
    path=OUT/"complete_supplement.csv"
    with path.open() as f:rows=list(csv.DictReader(f))
    assert [r["key"] for r in rows]==todo
    for r in rows:
        k=r["key"];s=sample[k];ref=int(r["ref"])
        assert 0<=ref<=s["turn"] and (ref>0)==(r["route"] in ("DETAIL","REUSE"))
        facts=[] if r["facts"]=="0" else list(map(int,r["facts"].split("+")))
        assert bool(facts)==(r["route"]=="REUSE") and all(1<=j<=s["turn"] for j in facts)
        assert r["domain"] in ("AUDIO","VISUAL","OTHER") and r["route"] in ("DETAIL","REUSE","NEW","UNCLEAR")
        assert r["form"] in ("OPEN","BINARY") and r["comment"].strip()
        initial[k]=dict(key=k,domain=r["domain"],action=r["route"],ref=ref,
                        evidence=[dict(row=i,quote=source[s["release_id"]][i-1]["answer"]) for i in facts],
                        form=r["form"],rationale=r["comment"],stratum=s["stratum"])
    assert set(initial)==set(sample)
    obj=dict(n=len(initial),reviewer="Codex, full earlier human history and current question only",
             files={n:sha256((OUT/n).read_bytes()).hexdigest() for n in ("review_audit_test.json","random_audit.json",path.name)},
             rows=[initial[k] for k in sorted(initial)])
    (OUT/"complete_audit.json").write_text(json.dumps(obj,indent=2)+"\n")
    print("Verified",len(initial),"unique held-out source ratings.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("show","seal"))
    p.add_argument("first",nargs="?",type=int,default=0);p.add_argument("last",nargs="?",type=int,default=228)
    run(p.parse_args())
