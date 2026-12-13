"""Describe paired prompt costs by execution order and concurrent project inference."""
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from statistics import mean,median
import sys

from report import CACHE,HERE,MODELS,OUT,digest,read,write_fixed
from shared_timing import classify


def run(model):
    archive=read(HERE/(model+".json"))
    p=HERE/(model+"_paired.json");paired=read(p)
    assert paired["reviewed_sha"]==digest(HERE/(model+"_report.json"))
    stamp=digest(HERE/"frozen.json")
    assert archive["stamp"]==stamp
    seal=read(HERE/"frozen.json")
    events=[json.loads(line) for line in (OUT.parent/"tmp/evidence-same-card.jsonl").read_text().splitlines()]
    own=[e for e in events if e.get("job")=="detail_"+model and e["event"]=="start"]
    anchor_end=[];evidence=[]
    main_stamp=digest(OUT/"frozen.json")
    for e in own:
        anchor=e["anchor_model"]
        f=OUT/anchor/"trace_audit.json"
        assert digest(OUT/anchor/"sessions.jsonl")==read(f)["sessions_sha256"]
        clock_end=max(x.stat().st_mtime for x in (CACHE.parent/"scores"/main_stamp/anchor).glob("*.json"))
        t=datetime.fromisoformat(e["time"]).timestamp()
        if clock_end>t:anchor_end.append((t,clock_end))
        evidence.append(dict(admission=e,anchor_trace=digest(f),last_checkpoint=clock_end))
    reviewed=read(HERE/(model+"_report.json"))
    by_key={};previous=None
    times=[]
    for row in archive["rows"]:
        key=row["key"];file=CACHE.parent/"detail_scores"/stamp/model/(key+".json")
        assert digest(file)==reviewed["cases"][key]["checkpoint"]
        times.append((file.stat().st_mtime,key,row))
    for when,key,row in sorted(times):
        group=classify(previous,when,anchor_end)
        expected=sorted(("brief","detail"),key=lambda c:hashlib.sha256((key+c).encode()).digest())
        assert list(row["conditions"])==expected
        by_key[key]=dict(order=expected[0]+"_first",overlap=group,start_bound=previous,end_bound=when,
                         device=row["device"])
        previous=when
    groups={}
    for cohort,keys in seal["cohorts"].items():
        cells=defaultdict(list)
        for key in keys:
            cells["all"].append(key)
            cells[by_key[key]["order"]].append(key)
            cells[by_key[key]["overlap"]].append(key)
        groups[cohort]={}
        for name,members in cells.items():
            rows=[paired["rows"][k] for k in members]
            groups[cohort][name]=dict(n=len(members),**{field:dict(mean=mean(r[field] for r in rows),
                        median=median(r[field] for r in rows)) for field in ("change_prior_ms","change_final_ms","change_session_ms")})
    write_fixed(HERE/(model+"_timing.json"),dict(paired_sha=digest(p),rows=by_key,concurrent_anchor_sources=evidence,
        groups=groups,note="Bounded using atomic checkpoint times on the same workstation. Overlap categories concern the logged concurrent primary project reader only. Other users' work is unmeasured. Order strata are descriptive sensitivities and can differ in recording length and turn composition."))
    for c,data in groups.items():
        print(c,[(k,s["n"],round(s["change_session_ms"]["mean"])) for k,s in data.items()])


if __name__=="__main__":
    assert sys.argv[1] in MODELS
    run(sys.argv[1])
