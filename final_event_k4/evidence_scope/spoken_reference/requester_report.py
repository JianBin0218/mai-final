"""Meeting-held-out transfer, stratified by prior occurrence of the person making the repair request.

This describes the existing observational series. Speaker identity does not enter the
route. Other interlocutors may recur, and reference and repetition requests are not
balanced across the two groups. Report raw counts in small cells and deletion ranges.
"""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
sys.path.insert(0,str(D.parent))
from intake_meetings import transcripts, read, sha, fixed


def requester(key, data):
    meeting,segment=key.split("-")
    return next(r["speaker"] for r in data[meeting] if r["id"]==int(segment))


def run(mode):
    routes=read(D/"transfer_results.json")["rows"]
    data=transcripts()
    previous={requester(k,data) for k in read(D/"quote_cases.json")}
    who={k:requester(k,data) for k in routes}
    assert all(who.values()) and len(who)==26
    coverage=read(D.parent/"source_overlap.json")["icsi"]["requester_overlap"]["all"]
    assert sum(v in previous for v in who.values())==coverage["seen_requests"]
    if mode=="text":
        banks={"transcript":{k:r["conditions"] for k,r in routes.items()}}
        labels=D/"transfer_grades.csv"
        audit=read(D/"transfer_summary.json")["summary"]
    else:
        assert mode=="pcm"
        from pcm_report import bank
        _,banks=bank()
        labels=D/"pcm_grades.csv"
        audit=read(D/"pcm_summary.json")["rows"]
    with labels.open() as f:
        reviewed=list(csv.DictReader(f))
    grades={r["key"]:r["verdict"] for r in reviewed}
    assert len(grades)==len(reviewed) and set(grades.values())<={"full","partial","wrong","abstain"}
    result={}
    for model,rows in banks.items():
        assert rows.keys()==routes.keys()
        summaries={}
        for category in ("all","reference","repetition"):
            for bucket in ("all","seen","unseen"):
                keys=[k for k,r in routes.items() if (category=="all" or r["kind"]==category)
                      and (bucket=="all" or (who[k] in previous)==(bucket=="seen"))]
                if not keys:continue
                methods={}
                for policy in ("previous","actual","learned"):
                    tally=Counter();wait=0.;speaker_deltas=defaultdict(list)
                    for k in keys:
                        ask=policy=="actual" or (policy=="learned" and routes[k]["route"]["learned"])
                        pick="actual" if ask else "previous";record=rows[k][pick]
                        grade=grades[record["id"]]
                        correct=int(grade=="full")
                        tally[grade]+=1;tally["requests"]+=int(ask)
                        if mode=="pcm":
                            tally["audio_reads"]+=record["reads"];tally["audio_bytes"]+=record["bytes"]
                        wait+=routes[k]["conditions"][pick]["wait"]
                        speaker_deltas[who[k]].append(correct-int(grades[rows[k]["previous"]["id"]]=="full"))
                    deltas=[v for ds in speaker_deltas.values() for v in ds]
                    omitted=[(sum(deltas)-sum(ds))/(len(deltas)-len(ds))
                             for ds in speaker_deltas.values() if len(ds)<len(deltas)]
                    methods[policy]=dict(n=len(keys),meetings=len({routes[k]["meeting"] for k in keys}),
                        requesters=len(speaker_deltas),correct=tally["full"],counts=dict(tally),
                        mean_wait_seconds=wait/len(keys),delta_vs_previous=sum(deltas)/len(keys),
                        leave_one_requester_out_range=[min(omitted),max(omitted)] if omitted else None)
                    if bucket=="all":
                        ref=audit[category][policy] if mode=="text" else audit[model][category][policy]["counts"]
                        assert ref.get("correct",ref.get("full",0))==tally["full"] and ref["requests"]==tally["requests"]
                summaries[category+"/"+bucket]=methods
        result[model]=summaries
    files=[D/"quote_cases.json",D/"transfer_results.json",labels,D.parent/"source_overlap.json",
           D/("transfer_summary.json" if mode=="text" else "pcm_summary.json"),Path(__file__)]
    fixed(D/f"requester_{mode}.json",dict(files={str(p):sha(p) for p in files},models=result))
    for model,summary in result.items():
        for group in ("all/seen","all/unseen","reference/unseen","repetition/unseen"):
            print(model,group,[(p,r["correct"],r["n"],r["counts"]["requests"]) for p,r in summary[group].items()])


if __name__=="__main__":run(sys.argv[1])
