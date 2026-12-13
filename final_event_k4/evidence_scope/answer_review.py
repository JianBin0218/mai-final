"""Blind check of reference-based grading, including naturally worded binary and open answers."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from grade_packets import grade_key
from intake import CACHE, OUT
from reliability import comparison

MODELS=("voxtral","qwen","dasheng")


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fixed_panel():
    review={r["key"]:r for fname in ("review_audit_test.json","random_audit.json")
            for r in json.loads((OUT/fname).read_text())["rows"]}
    with (OUT/"source_audio_test.csv").open() as f:
        fragile={r["key"] for r in csv.DictReader(f) if r["temporal_or_polarity_issue"]!="none"}
    def choose(cases,tag,n):
        return sorted(cases,key=lambda k:sha("independent-answer-review/"+tag+"/"+k))[:n]
    groups={}
    by={k:r for k,r in review.items() if r["domain"]=="AUDIO"}
    groups["acoustic_open"]=sorted(k for k,r in by.items() if r["form"]=="OPEN")
    groups["audited_scope_or_negation"]=sorted(fragile)
    groups["ordinary_acoustic_binary"]=choose([k for k,r in by.items() if r["form"]=="BINARY" and k not in fragile],
                                               "binary",8)
    groups["nonacoustic"]=choose([k for k,r in review.items() if r["domain"]!="AUDIO" and r["action"]!="UNCLEAR"],
                                 "nonacoustic",4)
    groups["ambiguous"]=sorted(k for k,r in review.items() if r["action"]=="UNCLEAR")
    keys=[k for ks in groups.values() for k in ks]
    assert len(keys)==len(set(keys))
    output=dict(groups=groups,context_draws_per_source=1,answer_draws_per_source=4,
                sampling="Uniform hash among unique final replies for that source, pooled over policies and models")
    path=OUT/"answer_review_panel.json"
    if path.exists():assert json.loads(path.read_text())==output
    else:path.write_text(json.dumps(output,indent=2)+"\n")
    return keys


def records(model, panel, inputs, source, available):
    path=OUT/model/"sessions.jsonl"
    if path.exists() and (OUT/model/"audit.json").exists():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((OUT/model/"audit.json").read_text())["prediction_sha256"]
        with path.open() as f:
            for line in f:
                record=json.loads(line)
                if record["key"] in panel:
                    yield record
        return
    if not available:
        raise FileNotFoundError(f"Missing audited archive for {model}")
    from changed_replies import acoustic_records
    yield from acoustic_records(model, inputs, source, panel, available=True)


def packets(available=False):
    panel=fixed_panel()
    inputs={r["key"]:r for r in json.loads((OUT/"sample.json").read_text())["samples"]}
    source=json.loads((CACHE/"CAP.json").read_text())
    seen={k:{} for k in panel}; contexts={k:{} for k in panel}
    for model in MODELS:
        for record in records(model,panel,inputs,source,available):
            k=record["key"]
            r=inputs[k];n=r["turn"];t=source[r["release_id"]];q=t[n]["question"];ref=t[n]["answer"]
            hist=[[v["question"],v["answer"]] for v in t[:n]]
            for v in record["rows"]:
                if v["turn"]!=n:continue
                code,o=grade_key("answer",history=hist,question=q,reference=ref,response=v["reply"])
                seen[k][code]=o
            actual=record["native_prefix"]
            if actual!=hist:
                code,o=grade_key("context",original=hist,actual=actual,question=q);contexts[k][code]=o
    packet={}
    for k in panel:
        if not available:assert seen[k]
        for source_bank,n in ((seen[k],4),(contexts[k],1)):
            for code in sorted(source_bank,key=lambda c:sha("select/"+k+"/"+c))[:n]:
                packet[code]=source_bank[code]
    ordered=sorted(packet,key=lambda k:sha("reader-order/"+k))
    result=[dict(id=k,**packet[k]) for k in ordered]
    if available:return result
    path=OUT/"answer_review_packets.jsonl"
    content="".join(json.dumps(dict(id=key,**packet[key]),ensure_ascii=False)+"\n" for key in ordered)
    if path.exists():assert path.read_text()==content
    else:path.write_text(content)
    return result


def repeated_judgments(packet,review):
    """Use the same complete hashed question, history and answer wherever both reviews saw it."""
    results={}
    for task,filename,length,column in (("answer","changed_reply_review.csv",18,"grade"),("context","prefix_transfer_review.csv",16,"context")):
        with (OUT/filename).open() as f:
            other=list(csv.DictReader(f))
        earlier={r["id"]:r[column] for r in other}
        assert len(earlier)==len(other)
        selected=[r["id"] for r in packet if r["task"]==task and r["id"] in review]
        assert len({k[:length] for k in selected})==len(selected)
        shared={k:(review[k]["label"],earlier[k[:length]]) for k in selected if k[:length] in earlier}
        values=list(shared.values())
        result=dict(selected=len(selected),agreement=comparison(values,len(values)),
                    disagreements=[dict(id=k,panel=a,other=b) for k,(a,b) in shared.items() if a!=b])
        if task=="answer":
            result["full_credit"]=comparison([(a=="fully",b=="fully") for a,b in values],len(values))
        results[task]=result
    return results


def compare():
    packet=packets()
    with (OUT/"answer_review.csv").open() as f:review={r["id"]:r for r in csv.DictReader(f)}
    assert {r["id"] for r in packet}<=set(review)
    lock=json.loads((OUT/"answer_review_locked.json").read_text())
    assert lock["packets_sha"]==hashlib.sha256((OUT/"answer_review_packets.jsonl").read_bytes()).hexdigest()
    assert lock["labels"]=={r["id"]:review[r["id"]]["label"] for r in packet}
    grading={}
    for model in MODELS:
        for r in json.loads((OUT/model/"grades.json").read_text())["scores"]:
            if r["id"] in grading:assert grading[r["id"]]==r["label"]
            grading[r["id"]]=r["label"]
    obj={}
    for task in ("answer","context"):
        ks=[r["id"] for r in packet if r["task"]==task]
        pairs=[(review[k]["label"],grading[k]) for k in ks]
        obj[task]=comparison(pairs,len(ks))
        if task=="answer":
            obj["fully_supported"]=comparison([(a=="fully",b=="fully") for a,b in pairs],len(ks))
    obj["same_reviewer_across_panels"]=repeated_judgments(packet,review)
    (OUT/"answer_review_agreement.json").write_text(json.dumps(obj,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("select","make","show","compare","unreviewed"))
    p.add_argument("start",nargs="?",type=int,default=0);p.add_argument("stop",nargs="?",type=int,default=6)
    a=p.parse_args()
    if a.action=="select":print("Selected",len(fixed_panel()),"original recordings before model outcomes")
    elif a.action=="make":print("Blind requests",len(packets()))
    elif a.action=="unreviewed":
        path=OUT/"answer_review.csv"
        existing=set()
        if path.exists():
            with path.open() as f:existing={r["id"] for r in csv.DictReader(f)}
        pending=[r for r in packets(True) if r["id"] not in existing]
        for r in pending[a.start:a.stop]:
            print(json.dumps(r,ensure_ascii=False))
    elif a.action=="compare":compare()
    else:
        for r in list(map(json.loads,(OUT/"answer_review_packets.jsonl").open()))[a.start:a.stop]:
            print(json.dumps(r,ensure_ascii=False))
