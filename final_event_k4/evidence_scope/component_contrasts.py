"""Compare routing actions on identical reviewed prefixes, preserving the sampling strata."""
from collections import defaultdict
import csv
import json

import numpy as np
from intake import OUT


def result(decision, gold):
    reuse=gold["action"]=="REUSE"
    allow={e["row"] for e in gold["evidence"]}
    action=decision["action"]
    hit=action=="reuse" and reuse and allow<=set(decision.get("facts",[]))
    need=gold["action"] in ("DETAIL","NEW")
    return dict(correct_decision=int(hit or (action=="read" and need) or
                                     (action=="clarify" and gold["action"]=="UNCLEAR")),
                false_reuse=int(action=="reuse") if need else None,
                correct_reuse=int(hit) if reuse else None,clarification=int(action=="clarify"),
                read=int(action=="read"))


def ci(strata):
    rng=np.random.default_rng(2026)
    total=sum(len(v) for v in strata.values())
    counts=np.zeros(10000)
    for _,values in sorted(strata.items()):
        x=np.asarray(values)
        ix=rng.integers(0,len(x),(10000,len(x)),dtype=np.int16)
        counts+=x[ix].sum(1)
    lo,hi=np.quantile(counts/total,[.025,.975])
    return lo,hi


def main(gold_files=("review_audit_test.json","random_audit.json"), output="component_contrasts.csv"):
    preds={r["key"]:r for r in json.loads((OUT/"components_test.json").read_text())["rows"]}
    gold={r["key"]:r for name in gold_files
          for r in json.loads((OUT/name).read_text())["rows"]}
    differences=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(list)
    for key,r in gold.items():
        p=preds[key]
        scores={m:result(d,r) for m,d in p["decisions"].items()}
        scores["always_read"]=result(dict(action="read"),r)
        for scope in (["all","audio"] if r["domain"]=="AUDIO" else ["all"]):
            for group in ("pooled_audited",p["stratum"]):
                for base in ("retrieval","unmasked","single","always_read"):
                    for metric,v in scores["full"].items():
                        if v is None:continue
                        g=(scope,group,metric,base)
                        differences[g][p["stratum"]].append(v-scores[base][metric])
                        counts[g].append((v,scores[base][metric]))
    rows=[]
    for g,groups in sorted(differences.items()):
        c=counts[g];n=len(c);lo,hi=ci(groups)
        rows.append(dict(domain=g[0],sample=g[1],metric=g[2],base=g[3],n=n,
                         full=sum(a for a,b in c),baseline=sum(b for a,b in c),
                         full_only=sum(a>b for a,b in c),baseline_only=sum(a<b for a,b in c),
                         delta=sum(a-b for a,b in c)/n,lo=lo,hi=hi))
    with (OUT/output).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("Paired component contrasts",len(rows),flush=True)

if __name__=="__main__":main()
