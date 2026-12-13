"""Review every remaining probability-sampled follow-up without targets or policy results."""
import argparse
import csv
import json
from collections import Counter
from intake import OUT, CACHE
from sample import rank


def main(args):
    samples=json.loads((OUT/"sample.json").read_text())["samples"]
    initial=json.loads((OUT/"review_audit_test.json").read_text())["rows"]
    original={r["key"]:r for r in initial if r["stratum"]=="probability"}
    population={r["key"]:r for r in samples if r["split"]=="test" and r["stratum"]=="probability"}
    more=sorted(set(population)-set(original),key=lambda key:rank("blind-supplement/"+key))
    assert len(population)==144 and len(more)==124
    source=json.loads((CACHE/"CAP.json").read_text())
    if args.action=="show":
        for key in more[args.start:args.stop]:
            r=population[key]
            turns=source[r["release_id"]]
            print("\n"+key)
            for i,t in enumerate(turns[:r["turn"]],1):
                print(f"{i}. {t['question']} / {t['answer']}")
            print("Q>",turns[r["turn"]]["question"])
        return
    with (OUT/"random_supplement.csv").open() as f:
        added=list(csv.DictReader(f))
    assert [r["key"] for r in added]==more
    for r in added:
        k=r["key"];s=population[k];n=s["turn"];ref=int(r["ref"])
        assert 0<=ref<=n and (ref>0)==(r["route"] in ("DETAIL","REUSE"))
        fs=[] if r["facts"]=="0" else list(map(int,r["facts"].split("+")))
        assert bool(fs)==(r["route"]=="REUSE") and all(0<i<=n for i in fs)
        assert r["domain"] in ("AUDIO","VISUAL","OTHER") and r["route"] in ("DETAIL","NEW","REUSE","UNCLEAR")
        assert r["form"] in ("BINARY","OPEN") and r["comment"].strip()
        original[k]=dict(key=k,domain=r["domain"],action=r["route"],ref=ref,form=r["form"],
                         evidence=[dict(row=i,quote=source[s["release_id"]][i-1]["answer"]) for i in fs],
                         rationale=r["comment"],stratum="probability")
    rows=[original[k] for k in sorted(original)]
    counts=Counter((r["domain"],r["action"]) for r in rows)
    output=dict(n=len(rows),counts={f"{domain}/{route}":v for (domain,route),v in sorted(counts.items())},
                reviewer="Codex; same blind rubric, full probability stratum",rows=rows)
    (OUT/"random_audit.json").write_text(json.dumps(output,indent=2)+"\n")
    print(output["counts"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("show","seal"))
    p.add_argument("start",type=int,nargs="?",default=0);p.add_argument("stop",type=int,nargs="?",default=124)
    main(p.parse_args())
