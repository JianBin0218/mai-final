"""Pair the same published question across readers after each replaces the earlier answers."""
from collections import Counter,defaultdict
from itertools import combinations
from math import comb
import sys

from component_contrasts import ci
from intake import OUT
from shared_gate import write_fixed
from trace_cost import read,digest

MODELS=("qwen","dasheng","voxtral")


def compare(cohort,models):
    assert cohort in ("reusable","random") and len(set(models))==len(models)>=2
    files={};traces={};counts={};methods={}
    metadata={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    for model in models:
        assert model in MODELS
        root=OUT/model
        audit=root/f"prefix_transfer_{cohort}.json";policies=root/f"prefix_policies_{cohort}.json"
        for p in (audit,policies):files[f"{model}/{p.name}"]=digest(p)
        records=read(audit);route=read(policies)
        assert route["review_sha"]==digest(audit) and records["cohort"]==cohort and records["model"]==model
        rows={r["source_key"]:r for r in records["rows"]}
        assert len(rows)==len(records["rows"])==(25 if cohort=="reusable" else 15)
        verified={}
        if cohort=="reusable":
            claims=root/"prior_claims_reusable.json";files[f"{model}/{claims.name}"]=digest(claims)
            evidence=read(claims);assert evidence["review_sha"]==digest(audit)
            verified={r["key"]:r["verdict"] for r in evidence["rows"]}
            assert set(verified)=={k for k,r in rows.items() if r["prior"]=="supported"}
        current={}
        for k,r in rows.items():
            supported=r["prior"]=="supported"
            s=dict(compatible=r["context"]=="compatible",supported=supported,prior=r["prior"])
            if cohort=="reusable":
                s.update(verdict=verified.get(k),supported_agrees=verified.get(k)=="agrees",
                         supported_conflicts=verified.get(k)=="conflicts")
            current[k]=s
        traces[model]=current
        fields=["compatible","supported"]+(["supported_agrees","supported_conflicts"] if cohort=="reusable" else [])
        counts[model]={f:sum(r[f] for r in current.values()) for f in fields}
        stats={}
        for arm in ("listen","frozen","topic","fact"):
            selected=[r for r in route["rows"] if r["arm"]==arm]
            seeds=3 if arm=="frozen" else 1
            assert len({(r["source_key"],r["seed"]) for r in selected})==len(selected)==seeds*len(rows)
            stat=Counter()
            for r in selected:
                v=current[r["source_key"]]
                assert r["native_prior"]==v["prior"]
                reuse=r["action"]=="reuse";cited=reuse and bool(r["sufficient_citation"])
                assert not cited or v["supported"]
                stat["read"]+=r["action"]=="read";stat["reuse"]+=reuse
                stat["reused_with_sufficient_citation"]+=cited
                stat["reuse_without_sufficient_citation"]+=reuse and not cited
                if cohort=="reusable":
                    stat["cited_prior_agrees_with_observer"]+=cited and v["supported_agrees"]
            stats[arm]={m:v/seeds for m,v in stat.items()}
        methods[model]=stats
    keys=sorted(traces[models[0]])
    assert all(set(keys)==set(traces[m]) for m in models)
    overlap={};differences={}
    for f in fields:
        overlap[f]=dict(Counter("+".join(m for m in models if traces[m][k][f]) or "none" for k in keys))
        for first,second in combinations(models,2):
            vals=defaultdict(list);plus=minus=0
            for k in keys:
                delta=int(traces[first][k][f])-int(traces[second][k][f])
                vals[metadata[k]["stratum"]].append(delta);plus+=delta==1;minus+=delta==-1
            lo,hi=ci(vals);n=plus+minus
            prob=min(1.,2*sum(comb(n,i) for i in range(min(plus,minus)+1))/2**n)
            differences[f"{first}-{second}/{f}"]=dict(first_only=plus,second_only=minus,paired_delta=(plus-minus)/len(keys),
                    ci=[float(lo),float(hi)],mcnemar_exact_two_sided=prob)
    tag="_".join(models)
    result=dict(cohort=cohort,n=len(keys),models=models,source_sha=digest(OUT/"sample.json"),inputs=files,
         note="Same source questions, different model-produced histories. Supported is textual entailment; observer agreement assesses the requested property. One row per source, with seed averages only for the frozen policy.",
         counts=counts,overlap=overlap,differences=differences,policy_counts=methods,rows={k:{m:traces[m][k] for m in models} for k in keys})
    write_fixed(OUT/f"prefix_overlap_{cohort}_{tag}.json",result)
    print(cohort,counts,overlap)


if __name__=="__main__":compare(sys.argv[1],sys.argv[2:])
