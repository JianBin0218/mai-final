"""Property-level agreement of actual cached and replayed replies with both observers."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

from prefix_transfer import panel
from intake import CACHE,OUT
from shared_gate import write_fixed
from trace_cost import read,digest

MODELS=("qwen","voxtral","dasheng")


def gather(models):
    raw=read(CACHE/"CAP.json")
    sample={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    stamp=digest(OUT/"frozen.json")
    bank={};groups={}
    for m in models:
        root=OUT/m
        claims=read(root/"prior_claims_reusable.json")
        assert claims["review_sha"]==digest(root/"prefix_transfer_reusable.json")
        verified=panel(m,"reusable")
        audits=read(root/"prefix_transfer_reusable.json")["rows"]
        supported={r["source_key"]:r for r in audits if r["prior"]=="supported" and r["context"]=="compatible"}
        policies=read(root/"prefix_policies_reusable.json");assert policies["review_sha"]==claims["review_sha"]
        links={(r["source_key"],r["arm"],r["seed"]):r for r in policies["rows"]}
        candidates={}
        for claim in claims["rows"]:
            k=claim["key"]
            if k not in supported:continue
            packet,check=verified[claim["context"]];assert k==check
            s=sample[k];n=s["turn"];target=raw[s["release_id"]][n]
            assert target["question"]==packet["question"] and target["answer"]==claim["reference"]
            case=read(CACHE.parent/"scores"/stamp/m/(k+".json"));assert case["key"]==k
            cells={}
            for r in case["rows"]:
                if r["history"]!="native" or r["turn"]!=n:continue
                arm=r["arm"];seed=r["seed"];link=links[k,arm,seed]
                assert r["action"]==link["action"]
                cell=dict(action=r["action"],cited=bool(link["sufficient_citation"]))
                for name,ref in (("prior",claim["claim"]),("observer",target["answer"])):
                    v=dict(question=target["question"],reference=ref,candidate=r["reply"])
                    key=hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
                    assert bank.get(key,v)==v
                    bank[key]=v;cell[name]=key
                cells[f"{arm}/{seed}"]=cell
            assert set(cells)=={"listen/17","fact/17","topic/17","frozen/17","frozen/23","frozen/41"}
            candidates[k]=cells
        assert set(candidates)==set(supported)
        groups[m]=candidates
    return bank,groups


def main(mode,model=None):
    models=[model] if model else [m for m in MODELS if (OUT/m/"prior_claims_reusable.json").exists()]
    assert models and all(m in MODELS for m in models)
    bank,groups=gather(models)
    p=OUT/"prefix_answer_review.csv"
    labels={}
    if p.exists():
        with p.open() as f:rows=list(csv.DictReader(f))
        labels={r["id"]:r["grade"] for r in rows}
        assert len(labels)==len(rows) and set(labels.values())<={"agrees","conflicts","unclear","nonanswer"}
    if mode=="unreviewed":
        for k,v in sorted(bank.items()):
            if k not in labels:print(json.dumps(dict(id=k,**v)))
        return
    assert mode=="one" and len(models)==1 and bank.keys()<=labels.keys()
    summary={}
    for m,cases in groups.items():
        for k,cells in cases.items():
            for name,c in cells.items():
                arm,seed=name.split("/")
                methods=[name]+(["frozen/mean"] if arm=="frozen" else [])
                for policy in methods:
                    s=summary.setdefault(policy,Counter())
                    w=1/3 if policy=="frozen/mean" else 1
                    reuse=c["action"]=="reuse";a=labels[c["prior"]];b=labels[c["observer"]]
                    s["n"]+=w;s["reads"]+=w*(c["action"]=="read");s["reuses"]+=w*reuse
                    s["sufficient_citation"]+=w*c["cited"]
                    s["agrees_with_prior"]+=w*(a=="agrees");s["agrees_with_observer"]+=w*(b=="agrees")
                    s["agrees_with_both"]+=w*(a==b=="agrees")
                    s["cited_reuse_agrees_with_both"]+=w*(c["cited"] and a==b=="agrees")
                    s["cited_reuse_conflicts_with_prior"]+=w*(c["cited"] and a=="conflicts")
                    s["cited_reuse_conflicts_with_observer"]+=w*(c["cited"] and b=="conflicts")
                    s["observer_full_property_gains_vs_replay"]+=w*(b=="agrees" and labels[cells["listen/17"]["observer"]]!="agrees")
                    s["observer_full_property_losses_vs_replay"]+=w*(b!="agrees" and labels[cells["listen/17"]["observer"]]=="agrees")
        write_fixed(OUT/m/"prefix_answer_agreement.json",dict(stamp=digest(OUT/"frozen.json"),
            protocol=digest(OUT/"PREFIX_ANSWER.md"),claims=digest(OUT/m/"prior_claims_reusable.json"),
            policy=digest(OUT/m/"prefix_policies_reusable.json"),supported_compatible=len(cases),
            meaning_grades={k:labels[k] for k in sorted(bank)},cases=cases,summary=summary))
        print(m,len(cases),summary["fact/17"],summary["listen/17"])


if __name__=="__main__":main(*sys.argv[1:])
