"""Assemble reader-independent blind packets and report paired source agreement and read cost."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from intake import CACHE
from grade_packets import grade_key,literal_bit
from trace_cost import read,digest
sys.path.insert(0,str(D))
from audit import fixed,MASK
MODELS=("qwen","dasheng","voxtral")


def gather(model_name=None,available=False):
    cases={r["key"]:r for r in read(D/"sample.json")["cases"]}
    lab={r["key"]:r for r in read(D/"prefix_audit.json")["records"]}
    raw=read(CACHE/"CAP.json");media=read(D/"media.json")
    expected={k for k,r in cases.items() if any(c["video"]==r["video"] and c["status"]=="decoded" for c in media["clips"])}
    stamp=hashlib.sha256(" ".join(digest(p) for p in (D/"media.json",D/"policy_test.json",D/"prefix_audit.json",
                    D.parent/"frozen.json",D/"COST.md",D/"listen.py")).encode()).hexdigest()
    bank={};models={}
    for model in MODELS:
        if model_name and model!=model_name:continue
        archive=D/(model+".json")
        if available and not archive.exists():
            folder=CACHE.parent/"support_readers"/stamp/model
            records={p.stem:read(p) for p in sorted(folder.glob("*.json"))}
            assert records.keys()<=expected
        else:
            data=read(archive);assert data["stamp"]==stamp and data["model"]==model
            assert set(data["excluded"])==set(cases)-expected
            records={r["key"]:r for r in data["results"]};assert len(records)==len(data["results"]) and records.keys()==expected
        models[model]=records
        for k,record in records.items():
            assert record["stamp"]==stamp and record["key"]==k
            s=cases[k];t=raw[s["release"]];n=s["turn"];q=t[n]["question"];ref=t[n]["answer"]
            assert set(record["conditions"])=={"intact",*lab[k]["edits"]}
            for condition,v in record["conditions"].items():
                masks=lab[k]["edits"].get(condition,[])
                hist=[[r["question"],MASK if i in masks else r["answer"]] for i,r in enumerate(t[:n],1)]
                assert set(v["executed"])=={r["acoustic_query"] for r in v["arms"].values() if r["read"]}
                assert len(v["arms"])==10
                for r in v["arms"].values():
                    assert bool(r["read"])==(r["action"]=="read") and r["reply"] is not None
                    if r["read"]:assert r["reply"]==v["executed"][r["acoustic_query"]]["reply"]
                    key,packet=grade_key("answer",history=hist,question=q,reference=ref,response=r["reply"])
                    r["grade_key"]=key
                    assert key not in bank or bank[key]==packet
                    bank[key]=packet
    return bank,models,lab,cases


def paired(values,groups):
    keys=list(values)
    if not keys:return None
    strat=defaultdict(list)
    for k in keys:strat[groups[k]["group"]].append(values[k])
    rng=np.random.default_rng(2026);draw=np.zeros(10000)
    for label,x in sorted(strat.items()):
        x=np.array(x,dtype=float);sample=rng.integers(0,len(x),(10000,len(x)));draw+=x[sample].sum(1)
    return dict(n=len(keys),delta=statistics.mean(values.values()),ci=(np.quantile(draw,[.025,.975])/len(keys)).tolist())


def reviewed():
    grades=read(D/"cache_meaning.json")["grades"].copy()
    path=D/"reply_review.csv"
    if path.exists():
        with path.open() as f:rows=list(csv.DictReader(f))
        assert len({r["key"] for r in rows})==len(rows)
        for r in rows:
            key=r["key"]
            assert grades.get(key,r["grade"])==r["grade"]
            grades[key]=r["grade"]
    assert set(grades.values())<={"fully","partial","contradicts","ungradable","nonanswer"}
    return grades


def report(mode):
    single=mode in ("one","one_literal")
    model_name=sys.argv[2] if single else None
    if single:assert model_name in MODELS
    bank,models,labels,cases=gather(model_name,available=mode=="unreviewed")
    if mode=="unreviewed":
        seen=reviewed()
        for key,p in sorted(bank.items()):
            if key not in seen:print(json.dumps(dict(id=key,**p)))
        return
    if mode=="pack":
        fixed(D/"blind_replies.json",dict(sorted(bank.items())))
        print(len(bank),"unique packets",flush=True);return
    if mode=="show":
        for k,p in list(sorted(bank.items()))[int(sys.argv[2]):int(sys.argv[3])]:
            print(k,p["question"],p["reference"],p["response"],sep=" | ")
        return
    refs=read(D/"references.json");targets=refs["targets"]
    grades={}
    if mode in ("report","one"):
        grades=reviewed()
        assert bank.keys()<=grades.keys()
        if not single:assert grades.keys()==bank.keys()
    res={}
    for model,records in models.items():
        md={};res[model]=md
        for condition in ("intact","witness","control"):
            for subset in ("all","audio","binary_audio"):
                keys=[k for k in records if condition in records[k]["conditions"] and
                      (condition=="intact" or (refs["edited"][k]["hidden"]=="requires_read" and refs["edited"][k]["control"]=="supported")) and
                      (subset=="all" or labels[k]["domain"]=="audio") and (subset!="binary_audio" or labels[k]["form"]=="binary")]
                if not keys:continue
                arms=records[keys[0]]["conditions"][condition]["arms"]
                for arm in (*arms,"frozen_mean"):
                    cells=defaultdict(dict);rates=defaultdict(dict)
                    for k in keys:
                        r=records[k]["conditions"][condition]["arms"]
                        anchors=set(int(i) for i in labels[k]["anchor"].split("|") if i!="0")
                        expected_action={"new":"read","reuse":"reuse","unclear":"clarify"}[labels[k]["need"]]
                        if condition!="intact":
                            expected_action={"witness":"read","control":"reuse"}[condition]
                        def values(x, reports_link):
                            value=dict(read=x["read"],gate_ms=x["gate_ms"],reader_ms=x["read_ms"],component_ms=x["gate_ms"]+x["read_ms"],
                                       bytes=x["bytes"],clarify=x["action"]=="clarify",reuse=x["action"]=="reuse")
                            correct=x["action"]==expected_action
                            value["action_correct"]=correct
                            value["correct_when_"+expected_action]=correct
                            if reports_link and condition=="intact" and labels[k]["need"]!="unclear":
                                if anchors:
                                    value["reference"]=x["ref"] in anchors
                                else:
                                    value["spurious_link"]=x["ref"]!=0
                            if targets[k]["meaning"] in ("yes","no") and labels[k]["form"]=="binary":
                                value["literal"]=literal_bit(x["reply"])==int(targets[k]["meaning"]=="yes")
                            if grades:value["fully"]=grades[x["grade_key"]]=="fully"
                            return value
                        group=([values(r[f"frozen{seed}"], True) for seed in (17,23,41)] if arm=="frozen_mean" else [values(r[arm], arm!="listen")])
                        base=values(r["listen"], False)
                        for m in group[0]:
                            score=statistics.mean(z[m] for z in group)
                            rates[m][k]=score
                            if m in base:cells[m][k]=score-base[m]
                    md["/".join((condition,subset,arm))]={m:dict(n=len(v),mean=statistics.mean(v.values()),vs_listen=paired(cells[m],cases))
                                                         for m,v in rates.items()}
    name="reader_summary" if grades else "reader_literal"
    inputs={m:digest(D/(m+".json")) for m in models}
    if single:
        fixed(D/(name+"_"+model_name+".json"),dict(input=inputs[model_name],model=res[model_name],
              grades={k:grades[k] for k in bank} if grades else None))
    else:
        for model in models:
            prior=D/(name+"_"+model+".json")
            if prior.exists():
                one=read(prior)
                assert one["input"]==inputs[model] and one["model"]==res[model]
                assert all(grades[k]==v for k,v in (one["grades"] or {}).items())
        fixed(D/(name+".json"),dict(inputs=inputs,review=digest(D/"reply_review.csv") if grades else None,
                                    cache_review=digest(D/"cache_meaning.json") if grades else None,models=res))
    print(name,len(bank))
if __name__=="__main__":
    report(sys.argv[1])
    if sys.argv[1] in ("one","report"):
        from paired_changes import run
        for model in ([sys.argv[2]] if sys.argv[1]=="one" else MODELS):run(model)
