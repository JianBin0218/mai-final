"""Audit which question the audio reader actually received in complete policy rollouts."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json

from grade_packets import grade_key
from intake import CACHE, OUT
from review import selected
from shared_gate import write_fixed
from trace_cost import ARMS, digest, read

MODELS = ("qwen", "dasheng", "voxtral")


def collect():
    stamp = digest(OUT / "frozen.json")
    original = read(CACHE / "CAP.json")
    assert digest(CACHE / "CAP.json") == read(OUT / "intake.json")["sha256"]["CAP.json"]
    sample = {r["key"]:r for r in selected("test") if r["stratum"] == "probability"}
    assert len(sample) == 20
    packets = {}
    cases = []
    for model in MODELS:
        sealed = read(OUT / model / "probability_outcomes.json")
        assert stamp == sealed["freeze_sha"]
        for key,s in sorted(sample.items()):
            path = CACHE.parent / "scores" / stamp / model / (key+".json")
            assert digest(path) == sealed["checkpoints"][key]
            case = read(path)
            rows = {(r["arm"],r["turn"]):r for r in case["rows"] if r["history"]=="rollout"}
            turns = original[s["release_id"]][:s["turn"]+1]
            assert len(rows) == len(turns)*len(ARMS) and case["key"] == key
            for arm in ARMS:
                previous = []
                same_history = True
                for j,turn in enumerate(turns):
                    q = turn["question"]
                    a,base = rows[arm,j],rows["listen",j]
                    assert base["acoustic_query"] == q
                    query = a["acoustic_query"]
                    rewrite = query is not None and query != q
                    pid = None
                    if rewrite:
                        pid, packet = grade_key("rewrite", history=list(previous), question=q, reader_question=query)
                        assert packets.get(pid,packet)==packet
                        packets[pid]=packet
                    different = a["reply"] != base["reply"]
                    cases.append(dict(model=model,key=key,turn=j,arm=arm,read=a["action"]=="read",
                                      action=a["action"],encoded=a["encoded"],rewrite=rewrite,packet=pid,
                                      previous_identical=same_history,reply_differs=different,ms=a["ms"]))
                    previous.append([q,a["reply"]])
                    same_history &= not different
    return cases,packets


def main(cmd,start,limit):
    cases,packets = collect()
    with (OUT/"rollout_question_review.csv").open() as f:
        grades = list(csv.DictReader(f))
    by_id={r["id"]:r for r in grades}
    assert len(by_id)==len(grades) and set(by_id)<=set(packets)
    if cmd=="pending":
        remaining=sorted(set(packets)-set(by_id),key=lambda k:hashlib.sha256(("masked/"+k).encode()).hexdigest())
        print("remaining",len(remaining),"of",len(packets))
        for ident in remaining[start:start+limit]:
            p=packets[ident]
            print(ident[:14],json.dumps([p["history"],p["question"],p["reader_question"]],ensure_ascii=False))
        return
    assert set(by_id)==set(packets)
    stats=defaultdict(Counter)
    sources=defaultdict(set)
    for r in cases:
        group=(r["model"],r["arm"])
        c=stats[group]
        c["turns"]+=1
        c["reads"]+=r["read"]
        c["encodes"]+=r["encoded"]
        c["rewrites"]+=r["rewrite"]
        if r["rewrite"]:
            grade=by_id[r["packet"]]
            assert grade["grade"] in {"equivalent","different","unclear"} and grade["note"]
            label=grade["grade"]
            c[label]+=1
            sources[(*group,label)].add(r["key"])
            if label=="different" and r["previous_identical"]:
                c["different_on_identical_history"]+=1
                c["different_on_identical_history_reply_changed"]+=r["reply_differs"]
        else:
            if r["read"] and r["previous_identical"]:
                c["unchanged_input_changed_output"]+=r["reply_differs"]
        if not r["previous_identical"] and r["read"] and not r["rewrite"]:
            c["changed_history_only"]+=1
            c["changed_history_only_reply_changed"]+=r["reply_differs"]
    summary=[]
    for (m,a),counter in stats.items():
        assert counter["turns"]==104 and counter["encodes"]==20
        summary.append(dict(model=m,arm=a,**counter,recordings_with_different_question=len(sources[m,a,"different"])))
    write_fixed(OUT/"rollout_questions_random.json",dict(sample_sha=digest(OUT/"sample.json"),
        archives={m:digest(OUT/m/"probability_outcomes.json") for m in MODELS},cases=cases,
        reviews=grades,summary=summary))
    for row in summary:print(row)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cmd",choices=("pending","report"))
    p.add_argument("start",type=int,nargs="?",default=0)
    p.add_argument("limit",type=int,nargs="?",default=15)
    a=p.parse_args()
    main(a.cmd,a.start,a.limit)
