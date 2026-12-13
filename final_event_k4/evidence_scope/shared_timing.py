"""Report the main study's paired latency by observed overlap with this project's parallel readers."""
from collections import defaultdict
from datetime import datetime
import json
from statistics import mean
import subprocess

from component_contrasts import ci
from intake import CACHE, OUT
from shared_gate import write_fixed
from trace_cost import read, digest


def intervals(events):
    windows=[]
    live={}
    for event in events:
        key=(event.get("job"),event.get("model"))
        when=datetime.fromisoformat(event["time"]).timestamp()
        if event["event"]=="start":
            assert key not in live
            live[key]=(when,event.get("anchor_model","qwen"))
        elif event["event"] in ("complete","failed"):
            start,anchor_model=live.pop(key)
            assert start<=when
            windows.append((start,when,*key,anchor_model))
    assert not live,"Wait for parallel readers to finish before summarizing timing."
    return windows


def classify(lo,hi,windows):
    if lo is None:return "unknown_start"
    assert lo<=hi
    overlap=sorted((max(a,lo),min(b,hi)) for a,b in windows if a<hi and b>lo)
    if not overlap:return "no_project_overlap"
    end=lo
    for a,b in overlap:
        if a>end:return "boundary"
        end=max(end,b)
    return "project_overlap" if end>=hi else "boundary"


def main():
    path=OUT.parent/"tmp/evidence-same-card.jsonl"
    from after_job import wait
    successor=OUT.parent/"tmp/evidence-successor.exit"
    if successor.exists() or subprocess.run(["tmux","has-session","-t","evidence-successor"],capture_output=True).returncode==0:
        assert wait("evidence-successor",successor)==0
    events=[json.loads(line) for line in path.read_text().splitlines()]
    spans=intervals(events)
    source={r["key"]:r for r in read(OUT/"complete_audit.json")["rows"] if r["domain"]=="AUDIO"}
    stamp=digest(OUT/"frozen.json")
    root=CACHE.parent/"scores"/stamp
    models=("voxtral","qwen","dasheng")
    archives={m:OUT/m/"sessions.jsonl" for m in models}
    for m,p in archives.items():assert digest(p)==read(OUT/m/"trace_audit.json")["sessions_sha256"]
    finished={m:max(p.stat().st_mtime for p in (root/m).glob("*.json")) for m in models}
    summary={};coverage={}
    for model in models:
        # Clip every overlap to the last scored recording of the reader providing the slot.
        periods=[(a,min(b,finished[anchor])) for a,b,j,m,anchor in spans if a<finished[anchor] and
                 (model==anchor or (model==m and j=="primary"))]
        cells=defaultdict(lambda:defaultdict(list));counts=defaultdict(int);last=None
        case_times=[]
        for line in archives[model].open():
            case=json.loads(line);k=case["key"];p=root/model/(k+".json")
            case_times.append((p.stat().st_mtime,k,case))
        assert len(case_times)==432
        for when,k,case in sorted(case_times,key=lambda r:r[0]):
            group=classify(last,when,periods);last=when
            counts[group]+=1
            if k not in source:continue
            by={(r["history"],r["arm"],r["seed"]):r for r in case["rows"] if r["history"]!="rollout"}
            for hist in ("human","native"):
                base=by[hist,"listen",17]
                for arm in ("fact","topic","frozen"):
                    selected=[by[hist,arm,s] for s in ((17,23,41) if arm=="frozen" else (17,))]
                    measured=mean(r["ms"] for r in selected)
                    read_rate=mean(r["action"]=="read" for r in selected)
                    for scale in (group,"all"):
                        cells[scale,hist,arm][source[k]["stratum"]].append((measured,base["ms"],read_rate))
        reports=[]
        for (group,hist,arm),bins in sorted(cells.items()):
            observations=[r for rows in bins.values() for r in rows]
            ds={s:[a-b for a,b,_ in rows] for s,rows in bins.items()}
            lo,hi=ci(ds)
            reports.append(dict(overlap=group,history=hist,arm=arm,n=len(observations),
                      mean_ms=mean(a for a,b,r in observations),replay_mean_ms=mean(b for a,b,r in observations),
                      delta_ms=mean(a-b for a,b,r in observations),lo=float(lo),hi=float(hi),
                      read_fraction=mean(r for a,b,r in observations)))
        assert sum(counts.values())==432 and all(r["n"]==len(source) for r in reports if r["overlap"]=="all")
        summary[model]=reports;coverage[model]=dict(counts)
    write_fixed(OUT/"shared_timing.json",dict(log_sha=digest(path),archive_shas={m:digest(p) for m,p in archives.items()},
                note="Checkpoint intervals and project co-run windows only; other workstation clients may be active in any group.",
                coverage=coverage,models=summary))
    print(coverage)


if __name__=="__main__":main()
