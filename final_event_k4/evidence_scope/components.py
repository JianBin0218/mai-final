"""Audit support checks on shared human prefixes, independent of acoustic backbone inference."""
import csv
from collections import Counter
from hashlib import sha256
import json
import sys

from actions import fact_action
from calibrate import load_review
from intake import CACHE, OUT

NAMES=("full","retrieval","unmasked","single")
THRESHOLDS=[i/20 for i in range(-2,22)]


def decide(row,question,method,cfg):
    if method=="full":
        return fact_action(row,cfg,question)
    if method=="single":
        row=dict(row,candidates=[c for c in row["candidates"] if len(c["facts"])==1])
    if method=="retrieval":
        # Keep the same retriever with access to old answers; remove the FLAN sufficiency check.
        row=dict(row,candidates=[dict(c,support=0.,masked=0.) for c in row["candidates"] if len(c["facts"])==1])
    return fact_action(row,cfg,question)


def hypothesis():
    settings=json.loads((OUT/"settings.json").read_text())
    vals={r["key"]:r for r in json.loads((OUT/"fact_dev.json").read_text())}
    labels=load_review()
    src=json.loads((CACHE/"CAP.json").read_text())
    qs={r["key"]:src[r["release_id"]][r["turn"]]["question"] for r in
        json.loads((OUT/"sample.json").read_text())["samples"] if r["split"]=="dev"}
    assert set(labels)<=set(qs) and set(qs)==set(vals)
    result={"full":settings}
    for method in NAMES[1:]:
        trial=[]
        masks=[0.] if method in ("unmasked","retrieval") else [.5,1.]
        thresholds=THRESHOLDS if method!="unmasked" else [i/20 for i in range(-2,27)]
        for mask in masks:
            for threshold in thresholds:
                cfg=dict(settings,mask_weight=mask,reuse_threshold=threshold)
                if method=="retrieval":cfg["rank_weight"]=1.
                npos=sum(r["route"]=="REUSE" for r in labels.values())
                hits=false=0
                for key,r in labels.items():
                    d=decide(vals[key],qs[key],method,cfg)
                    if d["action"]=="reuse":
                        gold=({7,8} if key=="TE074-9" else {int(r["fact"])})
                        grounded=(r["route"]=="REUSE" and gold<=set(d.get("facts",[])))
                        hits+=grounded;false+=not grounded
                utility=hits/npos-false/(len(labels)-npos)
                trial.append((utility,-false,threshold,mask,cfg))
        result[method]=max(trial,key=lambda a:a[:4])[-1]
    target=OUT/"component_settings.json"
    obj=dict(methods=result,script_sha256=sha256(__file_bytes()).hexdigest(),
             scope="Additional diagnostic after language audit, before acoustic outcomes. Dev fitting only; no changes to deployed policy.")
    if target.exists():assert json.loads(target.read_text())==obj
    else:target.write_text(json.dumps(obj,indent=2)+"\n")


def __file_bytes():
    from pathlib import Path
    return Path(__file__).read_bytes()


def infer():
    import torch
    from fact_reader import FactReader
    from pathlib import Path
    torch.set_num_threads(2)
    e=json.loads((OUT/"frozen.json").read_text())
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in e["files"].items())
    hyp=json.loads((OUT/"component_settings.json").read_text())
    assert sha256(__file_bytes()).hexdigest()==hyp["script_sha256"]
    stamp=sha256((OUT/"frozen.json").read_bytes()+(OUT/"component_settings.json").read_bytes()).hexdigest()
    dest=CACHE.parent/"component_audit"/stamp;dest.mkdir(parents=True,exist_ok=True)
    source=json.loads((CACHE/"CAP.json").read_text())
    chosen=[r for r in json.loads((OUT/"sample.json").read_text())["samples"] if r["split"]=="test"]
    policy=FactReader("cpu")
    for r in chosen:
        p=dest/(r["key"]+".json")
        if p.exists():continue
        raw=source[r["release_id"]]
        history=[(z["question"],z["answer"]) for z in raw[:r["turn"]]]
        q=raw[r["turn"]]["question"]
        obs=policy.assess(history,q)
        ds={m:decide(obs,q,m,cfg) for m,cfg in hyp["methods"].items()}
        stage=p.with_suffix(".part")
        stage.write_text(json.dumps(dict(key=r["key"],stratum=r["stratum"],decisions=ds,observed=obs))+"\n")
        stage.replace(p)
    rows=[json.loads((dest/(r["key"]+".json")).read_text()) for r in chosen]
    (OUT/"components_test.json").write_text(json.dumps(dict(stamp=stamp,rows=rows))+"\n")


def summarize():
    data=json.loads((OUT/"components_test.json").read_text())
    rows={r["key"]:r for r in data["rows"]}
    labels={r["key"]:r for name in ("review_audit_test.json","random_audit.json")
            for r in json.loads((OUT/name).read_text())["rows"]}
    report=[]
    for name in NAMES:
        for stratum in ("probability","qualified_sound","other_sound","implicit_next","audited_combined"):
            for domain in ("all","audio"):
                cases=[(g,rows[k]["decisions"][name]) for k,g in labels.items()
                       if (stratum=="audited_combined" or rows[k]["stratum"]==stratum)
                       and (domain=="all" or g["domain"]=="AUDIO")]
                counts=Counter()
                for gold,d in cases:
                    reuse=d["action"]=="reuse";pos=gold["action"]=="REUSE"
                    expected={e["row"] for e in gold["evidence"]}
                    counts["eligible"]+=pos
                    counts["reuse"]+=reuse
                    counts["linked_support"]+=int(pos and reuse and expected<=set(d.get("facts",[])))
                    counts["false_reuse"]+=int(reuse and not pos)
                    counts["wrong_citation"]+=int(reuse and pos and not expected<=set(d.get("facts",[])))
                    counts["clarify"]+=d["action"]=="clarify"
                    counts["need_read"]+=gold["action"] in ("NEW","DETAIL")
                    counts["read_on_need"]+=int(d["action"]=="read" and gold["action"] in ("NEW","DETAIL"))
                    counts["clarify_on_unclear"]+=int(d["action"]=="clarify" and gold["action"]=="UNCLEAR")
                    counts["unclear"]+=gold["action"]=="UNCLEAR"
                report.append(dict(method=name,stratum=stratum,domain=domain,n=len(cases),
                    **{k:counts[k] for k in ("eligible","reuse","linked_support","false_reuse","wrong_citation",
                                             "clarify","need_read","read_on_need","unclear","clarify_on_unclear")}))
    with (OUT/"component_audit.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(report[0]));w.writeheader();w.writerows(report)
    for r in report:
        if r["stratum"]=="audited_combined" and r["domain"]=="audio":print(r,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="fit":hypothesis()
    elif sys.argv[1]=="infer":infer();summarize()
    else:raise ValueError(sys.argv[1])
