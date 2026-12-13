"""Account for shared replay losses and distinguish evidence selection from sufficiency on the same recordings."""
from collections import Counter
import sys

from anchor_sensitivity import anchors
from intake import OUT,CACHE
from shared_gate import records,signature,write_fixed
from trace_cost import read,digest


def run(models):
    assert len(models)>=2 and len(set(models))==len(models) and set(models)<={"qwen","dasheng","voxtral"}
    reviewed={m:read(OUT/m/"independent_outcomes.json") for m in models}
    sessions={m:records(m) for m in models}
    refs=anchors()
    certificates=read(OUT/"certificate_reader.json")
    samples={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    source=read(CACHE/"CAP.json");assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    keys={k for k,v in reviewed[models[0]]["cases"].items() if (v["first"],v["second"])==("DETAIL","AUDIO/DETAIL")}
    for m in models:
        assert keys=={k for k,v in reviewed[m]["cases"].items() if (v["first"],v["second"])==("DETAIL","AUDIO/DETAIL")}
        assert reviewed[m]["inputs"]["sessions.jsonl"]==certificates["sessions"][m]==digest(OUT/m/"sessions.jsonl")
    bykey={};counts=Counter()
    for k in sorted(keys):
        item=samples[k];dialog=source[item["release_id"]];n=item["turn"]
        rows={m:sessions[m][k]["human","fact"] for m in models}
        facts=rows[models[0]]["facts"];action=rows[models[0]]["action"]
        assert all(signature(z)==signature(rows[models[0]]) for z in rows.values())
        if action=="reuse":assert len({r["reply"] for r in rows.values()})==1
        accepted={refs[k]["ref"],*[j for j,v in refs[k]["newer"].items() if v=="yes"]} if k in refs else set()
        addressed=bool(set(facts)&accepted)
        cert=certificates["cases"][k]
        out=dict(action=action,earliest_or_audited_later_anchor_cited=addressed,
                anchored=k in refs,reuse_certificate=bool(cert["hit"]),question=dialog[n]["question"],
                cited=[dict(turn=j,question=dialog[j-1]["question"],answer=dialog[j-1]["answer"]) for j in facts],by_model={})
        outcomes=[]
        for m in models:
            r=reviewed[m]["cases"][k];outcomes.append(r["phi"])
            out["by_model"][m]=dict(phi=r["phi"],codex=r["codex"],full_route=r["route_grade"],full_listen=r["replay_grade"],
                cached=rows[m]["reply"] if action=="reuse" else None,direct=sessions[m][k]["human","listen"]["reply"])
        bykey[k]=out
        counts[action, addressed, cert["hit"], tuple(outcomes)]+=1
    write_fixed(OUT/("detail_overlap_"+"_".join(models)+".json"),dict(models=models,
        inputs={m:digest(OUT/m/"independent_outcomes.json") for m in models},certificate=digest(OUT/"certificate_reader.json"),
        anchors=digest(OUT/"newer_anchor_review.csv"),rows=bykey,cells=[
            dict(action=act,cites_anchor=ref,certificate_hit=hit,deltas=list(deltas),n=n)
            for (act,ref,hit,deltas),n in sorted(counts.items())]))
    print("Shared source cases",len(bykey),"skipped",sum(v["action"]=="reuse" for v in bykey.values()))
    print("Skipped cases",[(g,n) for g,n in sorted(counts.items()) if g[0]=="reuse"])


if __name__=="__main__":run(sys.argv[1:])
