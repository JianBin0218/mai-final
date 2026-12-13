"""Counterfactual final-turn skip filters using the annotated human prefix and recorded replies."""
from collections import Counter,defaultdict
import sys

from component_contrasts import ci
from shared_gate import write_fixed
from intake import OUT
from trace_cost import digest,read


def report(model):
    root=OUT/model
    p=root/"changed_reply_semantics.json";audit=read(p)
    assert audit["input_sha"]==digest(root/"sessions.jsonl") and audit["ref_sha"]==digest(OUT/"complete_source_audit.json")
    proofs={r["key"]:r for r in read(OUT/"complete_audit.json")["rows"] if r["domain"]=="AUDIO"}
    assert set(proofs)=={r["key"] for r in audit["cases"]} and len(proofs)==len(audit["cases"])==186
    summary={}
    for policy in ("observed","eligible_only","primary_citation_only"):
        stats=Counter();sems=defaultdict(list);polarity=defaultdict(list)
        for r in audit["cases"]:
            gold=proofs[r["key"]]
            assert r["route"]==gold["action"] and r["action"] in ("read","reuse")
            reuse=r["action"]=="reuse"
            if policy=="eligible_only":reuse=reuse and r["route"]=="REUSE"
            if policy=="primary_citation_only":reuse=reuse and bool(r["cited_required"])
            sem=r["full_credit_change"] if reuse else 0
            stats["reads"]+=int(not reuse)
            stats["reuses"]+=reuse
            stats["full_gains"]+=sem==1
            stats["full_losses"]+=sem==-1
            sems[r["stratum"]].append(sem)
            if r["literal"] is not None:
                delta=r["literal"] if reuse else 0
                stats["meaning_binary_n"]+=1
                stats["binary_gains"]+=delta==1
                stats["binary_losses"]+=delta==-1
                polarity[r["stratum"]].append(delta)
        assert stats["reads"]+stats["reuses"]==186 and stats["meaning_binary_n"]==124
        summary[policy]=dict(stats,full_delta=(stats["full_gains"]-stats["full_losses"])/186,
                   full_delta_interval=list(map(float,ci(sems))),binary_delta_interval=list(map(float,ci(polarity))))
    result=dict(changes_sha=digest(p),proofs_sha=digest(OUT/"complete_audit.json"),n=186,summary=summary,
            note="Diagnostic on matched final turns with human prefixes. Retain the actual returned cache answer only when the filter passes; substitute its paired direct replay otherwise. The two filtered policies use test annotations. The citation filter requires inclusion of the recorded primary proof, and may reject an alternative valid proof. Latency of an implementable gate is not estimated.")
    write_fixed(root/"certified_reuse_control.json",result)
    print(model,summary["primary_citation_only"])


def compare():
    models=("qwen","dasheng","voxtral")
    rows=[];inputs={}
    for model in models:
        folder=OUT/model
        current=folder/"certified_reuse_control.json"
        endpoints=folder/"human_observer_endpoints.json"
        saved=read(current);assert saved["changes_sha"]==digest(folder/"changed_reply_semantics.json")
        audited=read(folder/"trace_audit.json")
        assert audited["recordings"]==432 and audited["sessions_sha256"]==digest(folder/"sessions.jsonl")
        values=read(endpoints)["rows"]
        def metric(arm,name):
            return next(v for v in values if (v["arm"],v["metric"],v["scope"],v["seed"])==(arm,name,"acoustic","17"))
        obs=saved["summary"]["observed"]
        replay=metric("listen","polarity");route=metric("fact","polarity");reads=metric("fact","read")
        assert replay["n"]==route["n"]==124 and reads["n"]==186
        assert reads["total"]==obs["reads"] and route["total"]-replay["total"]==obs["binary_gains"]-obs["binary_losses"]
        rows.append(dict(model=model,direct_binary=replay,route_binary=route,route_reads=reads,
                         route_ms=metric("fact","ms"),filters=saved["summary"]))
        inputs[model]=dict(sessions=audited["sessions_sha256"],endpoints=digest(endpoints),control=digest(current))
    write_fixed(OUT/"certified_reuse_three_models.json",dict(inputs=inputs,rows=rows,
        sampling="All 186 acoustic follow-ups in the four-stratum deployment evaluation. Three models evaluated on the same sources; the evidence policy has no writer-seed dependence."))
    for r in rows:
        print(r["model"],r["route_reads"]["total"],r["route_binary"]["total"],r["direct_binary"]["total"],
              r["filters"]["observed"]["full_gains"],r["filters"]["observed"]["full_losses"])


if __name__=="__main__":
    if sys.argv[1]=="compare":compare()
    else:report(sys.argv[1])
