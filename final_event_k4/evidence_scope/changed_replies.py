"""Audit every change in reply between frozen evidence checking and matched replay."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from grade_packets import grade_key,literal_bit
from component_contrasts import ci
from intake import CACHE,OUT
from trace_cost import read,digest,verify
from review import selected


def normalize(reply):
    return " ".join(reply.strip().lower().split())


def acoustic_records(model, items, source, labels, available):
    if not available:
        folder=OUT/model
        assert digest(folder/"sessions.jsonl")==read(folder/"trace_audit.json")["sessions_sha256"]
        with (folder/"sessions.jsonl").open() as archive:
            yield from map(json.loads, archive)
        return
    stamp=digest(OUT/"frozen.json")
    media={r["video"]:r for r in read(OUT/"media_all.json")["clips"]}
    rollouts={r["key"] for r in selected("test")}
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    for key in labels:
        path=CACHE.parent/"scores"/stamp/model/(key+".json")
        if path.exists():
            item=items[key]
            record=read(path)
            verify(record,item,source[item["release_id"]],media[item["video"]],key in rollouts,stamp)
            yield record


def load(model, available=False):
    labs={r["key"]:r for r in read(OUT/"complete_audit.json")["rows"] if r["domain"]=="AUDIO"}
    source=read(CACHE/"CAP.json");meaning={r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    items={r["key"]:r for r in read(OUT/"sample.json")["samples"]}
    bank={};cases=[]
    for record in acoustic_records(model,items,source,labs,available):
        k=record["key"]
        if k not in labs:continue
        s=items[k];original=source[s["release_id"]];n=s["turn"];q=original[n]["question"];ref=original[n]["answer"]
        history=[[t["question"],t["answer"]] for t in original[:n]]
        rows={r["arm"]:r for r in record["rows"] if r["history"]=="human" and r["seed"]==17}
        candidate,base=rows["fact"],rows["listen"]
        r=dict(key=k,stratum=s["stratum"],route=labs[k]["action"],action=candidate["action"],
               same=normalize(candidate["reply"])==normalize(base["reply"]),literal=None,cited_required=None)
        if meaning[k]["uncomplicated"]:
            gold=int(meaning[k]["meaning"]=="yes")
            r["literal"]=int(literal_bit(candidate["reply"])==gold)-int(literal_bit(base["reply"])==gold)
        if candidate["action"]=="reuse" and labs[k]["action"]=="REUSE":
            r["cited_required"]={v["row"] for v in labs[k]["evidence"]}<=set(candidate["facts"])
        if not r["same"]:
            for tag,row in (("a",candidate),("b",base)):
                ident,obj=grade_key("answer",history=history,question=q,reference=ref,response=row["reply"])
                bank[ident]=obj;r[tag]=ident
        cases.append(r)
    if not available:
        assert len(cases)==len(labs)==186
    return bank,cases


def main(model,cmd,start,stop):
    bank,cases=load(model,available=cmd=="unreviewed")
    path=OUT/"changed_reply_review.csv";reviews={}
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                assert r["id"] not in reviews;reviews[r["id"]]=r
    if cmd in ("show","unreviewed"):
        order=sorted(bank,key=lambda k:sha256(("changed/"+k).encode()).hexdigest())
        for i in [v for v in order if v[:18] not in reviews][start:stop]:
            v=bank[i]
            print(i[:18],v["question"],v["reference"],v["response"],sep=" | ")
        return
    if cmd=="context":
        for i,v in bank.items():
            if i.startswith(sys.argv[-1]):print(v["history"])
        return
    summary=Counter();groups=defaultdict(list);counts=Counter()
    for r in cases:
        if r["same"]:
            delta=0
        else:
            for field,target in (("a","candidate_grade"),("b","replay_grade")):
                grading=reviews[r[field][:18]]
                assert grading["grade"] in ("fully","partial","contradicts","ungradable","nonanswer") and grading["note"]
                r[target]=grading["grade"]
            delta=int(r["candidate_grade"]=="fully")-int(r["replay_grade"]=="fully")
            counts[r["candidate_grade"],r["replay_grade"]]+=1
        r["full_credit_change"]=delta;groups[r["stratum"]].append(delta)
        summary[r["route"],r["action"],r["literal"],delta]+=1
    vals=[v for rows in groups.values() for v in rows];lo,hi=ci(groups)
    obj=dict(model=model,input_sha=digest(OUT/model/"sessions.jsonl"),ref_sha=digest(OUT/"complete_source_audit.json"),
             n=len(cases),changed=sum(not r["same"] for r in cases),unique_requests=len(bank),gained=vals.count(1),lost=vals.count(-1),
             delta=sum(vals)/len(vals),lo=float(lo),hi=float(hi),cases=cases,
             grade_pairs=[dict(candidate=a,replay=b,n=n) for (a,b),n in sorted(counts.items())],
             review={i:reviews[i[:18]] for i in sorted(bank)})
    p=OUT/model/"changed_reply_semantics.json"
    if p.exists():assert read(p)==obj
    else:p.write_text(json.dumps(obj,indent=2)+"\n")
    print({k:obj[k] for k in ("n","changed","unique_requests","gained","lost","delta","lo","hi")})



def compare_graders(model):
    from reliability import comparison
    folder=OUT/model;path=folder/"changed_reply_semantics.json"
    if not path.exists():return
    primary=read(path)
    automatic=read(folder/"grades.json")
    assert automatic["input_sha256"]==digest(folder/"grade_input.jsonl")
    bank={r["id"]:r["label"] for r in automatic["scores"]}
    manual=primary["review"]
    pairs=[(v["grade"],bank[k]) for k,v in manual.items()]
    votes=[]
    for r in primary["cases"]:
        if r["same"]:votes.append(0)
        else:votes.append(int(bank[r["a"]]=="fully")-int(bank[r["b"]]=="fully"))
    result=dict(manual_sha=digest(path),automatic_sha=digest(folder/"grades.json"),labels=comparison(pairs,len(pairs)),
                full_agreement=comparison([(str(a=="fully"),str(b=="fully")) for a,b in pairs],len(pairs)),
                automatic_gained=votes.count(1),automatic_lost=votes.count(-1))
    dst=folder/"changed_reply_agreement.json"
    if dst.exists():assert read(dst)==result
    else:dst.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    import sys
    if sys.argv[2]=="context":main(sys.argv[1],"context",0,0)
    else:main(sys.argv[1],sys.argv[2],*(map(int,sys.argv[3:]) if len(sys.argv)>3 else (0,1000)))
