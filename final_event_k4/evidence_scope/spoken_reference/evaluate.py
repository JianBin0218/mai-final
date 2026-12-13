"""Test whether the observed clarification reply resolves an independently posed claim."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
sys.path.insert(0,str(D.parent))
from intake_meetings import transcripts, read, sha
from fact_reader import FactReader
import torch


def csv_rows(path):
    with path.open() as f:
        return {r["key"]:r for r in csv.DictReader(f)}


def displaced(rows,c):
    n=len(c["following"])
    # Preserve segment count, meeting and a minimum separation; select without labels.
    valid=[j for j in range(len(rows)-n+1)
           if (max(x["end"] for x in rows[j:j+n])<c["query"]["start"]-90 or
               rows[j]["start"]>c["query"]["end"]+90)]
    j=min(valid,key=lambda i:hashlib.sha256(f"ICSI-control/{c['key']}/{i}".encode()).digest())
    return rows[j:j+n]


def lines(rows):
    return "\n".join(f"{r['speaker']}: {r['text']}" for r in rows)


def make_prompt(prefix,segments,prop):
    return ("Read the meeting transcript. Determine whether the interpretation of the earlier speaker "
            "is confirmed, contradicted, or still unknown. A listener's question alone does not confirm it.\n"
            +prefix+"\nFurther transcript:\n"+(lines(segments) or "(unavailable)")+
            "\nInterpretation: "+prop+"\nIs this interpretation correct? Answer yes, no, or unknown.")


def first_reply(rows,questioner):
    other=next((i for i,r in enumerate(rows) if r["speaker"]!=questioner),len(rows))
    turn=[]
    for r in rows[other:]:
        if turn and r["speaker"]!=turn[0]["speaker"]:break
        turn.append(r)
    return turn


def pack(model,c,prop,shifted):
    history=c["prior"][:]
    count=len(c["following"])
    while True:
        actual=c["following"][:count]
        inputs={"prefix":[],"actual":actual,"shifted":shifted[:count],
                "first_reply":first_reply(actual,c["query"]["speaker"])}
        prefix=lines([*history,c["query"]])
        size=max(len(model.tok.encode(make_prompt(prefix,rows,prop),verbose=False)) for rows in inputs.values())
        if size<=512:return prefix,inputs
        if history:history.pop(0)
        elif count:count-=1
        else:raise ValueError("The question alone exceeds the input budget")


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    model=FactReader("cpu")
    tokens=[model.tok.encode(s,add_special_tokens=False)[0] for s in ("yes","no","unknown")]
    assert len(set(tokens))==3
    hypotheses=csv_rows(D/"hypotheses.csv")
    sources=read(D/"sources.json")["cases"]
    assert {s["key"] for s in sources}==set(hypotheses)
    transcripts_by_meeting=transcripts()
    results={}
    for c in sources:
        k=c["key"]
        prop=hypotheses[k]["proposition"]
        if not prop:continue
        prefix,inputs=pack(model,c,prop,displaced(transcripts_by_meeting[c["meeting"]],c))
        packet={}
        for condition,segments in inputs.items():
            prompt=make_prompt(prefix,segments,prop)
            tic=time.perf_counter()
            x=model.tok(prompt,return_tensors="pt")
            assert x.input_ids.shape[1]<=512
            z=model.gen(**x,decoder_input_ids=torch.tensor([[model.gen.config.decoder_start_token_id]])).logits[0,0,tokens]
            scores=z.softmax(0).tolist()
            packet[condition]=dict(pred=("yes","no","unknown")[int(z.argmax())],
                binary=("yes","no")[int(z[:2].argmax())],tokens=x.input_ids.shape[1],scores=scores,segments=[s["id"] for s in segments],
                words=sum(len(s["text"].split()) for s in segments),
                speakers=len({s["speaker"] for s in segments}),
                ms=1000*(time.perf_counter()-tic))
        results[k]=packet
    groups=csv_rows(D/"uptake.csv")
    assert set(groups)==set(results)
    for c in sources:
        if c["key"] in groups:
            rows={str(s["id"]):s for s in c["following"]}
            refs=[rows[i] for i in groups[c["key"]]["citations"].split("+")]
            assert any(a["speaker"]!=c["query"]["speaker"] for a in refs)
    counted={k for k,v in groups.items() if v["verdict"] in ("yes","no")}
    summary={}
    assert all(set(map(int,groups[k]["citations"].split("+")))<=set(results[k]["actual"]["segments"]) for k in groups)
    for method in ("prefix","first_reply","actual","shifted"):
        eligible=[k for k in counted if results[k][method]["pred"]!="unknown"]
        good=lambda k,m:results[k][m]["binary"]==groups[k]["verdict"]
        rows=[results[k][method] for k in results]
        summary[method]=dict(n=len(counted),correct=sum(good(k,method) for k in counted),
            yes_correct=sum(good(k,method) for k in counted if groups[k]["verdict"]=="yes"),
            no_correct=sum(good(k,method) for k in counted if groups[k]["verdict"]=="no"),
            answered=len(eligible),selective_correct=sum(good(k,method) for k in eligible),
            abstain_uncertain=sum(results[k][method]["pred"]=="unknown" for k in groups if k not in counted),
            wins=sum(good(k,method) and not good(k,"prefix") for k in counted),
            losses=sum(good(k,"prefix") and not good(k,method) for k in counted),
            mean_words=sum(r["words"] for r in rows)/len(rows),mean_segments=sum(len(r["segments"]) for r in rows)/len(rows),
            mean_cpu_ms=sum(r["ms"] for r in rows)/len(rows))
    obj=dict(files={p.name:sha(p) for p in [D/n for n in ("sources.json","hypotheses.csv","uptake.csv","before.sha256","evaluate.py")]},
             queried=len(groups),yes=sum(r["verdict"]=="yes" for r in groups.values()),no=sum(r["verdict"]=="no" for r in groups.values()),
             rows=results,summary=summary)
    path=D/"results.json"
    if path.exists():
        old=read(path)
        assert obj["files"]==old["files"]
        assert all(old["rows"][k][m]["scores"]==r["scores"] for k,v in results.items() for m,r in v.items())
    else:
        stage=path.with_suffix(".tmp")
        stage.write_text(json.dumps(obj,indent=2)+"\n");stage.replace(path)
    print(obj["queried"],obj["yes"],obj["no"],summary)

if __name__=="__main__":run()
