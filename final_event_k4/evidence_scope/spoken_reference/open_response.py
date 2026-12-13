"""Free-answer recovery in spontaneously authored open referent clarifications."""
import hashlib
import json
import sys
from pathlib import Path
import torch

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from evaluate import csv_rows, displaced, first_reply, lines, transcripts, read, sha, FactReader


def prompt(q,prior,rows):
    return ("A person asked a clarification question during a meeting. Identify the specific thing they asked about. "
            "If the transcript does not establish it, answer unknown.\nEarlier conversation:\n"+lines(prior)
            +"\nListener's question: "+q["text"]+"\nFurther transcript:\n"+(lines(rows) or "(unavailable)")
            +"\nWhat specific thing did the listener mean to identify? Give a short answer.")


@torch.inference_mode()
def prepare():
    model=FactReader("cpu")
    torch.set_num_threads(2)
    meetings=transcripts()
    review=csv_rows(D/"open_reference.csv")
    hypotheses=csv_rows(D/"hypotheses.csv")
    assert set(review)=={k for k,v in hypotheses.items() if v["kind"]=="open"}
    cases=read(D/"sources.json")["cases"]; packets={};outputs={}
    for c in cases:
        k=c["key"]
        if k not in review or review[k]["gradeable"]!="yes":continue
        q=c["query"];actual=c["following"]
        assert all(any(int(i)==r["id"] for r in actual) for i in review[k]["citations"].split("+"))
        options={"prefix":[],"actual":actual,"shifted":displaced(meetings[c["meeting"]],c),
                 "first_reply":first_reply(actual,q["speaker"])}
        prior=c["prior"][:]
        while max(len(model.tok.encode(prompt(q,prior,v),verbose=False)) for v in options.values())>512:
            if not prior:raise ValueError("Continuation alone exceeds input limit")
            prior.pop(0)
        outputs[k]={}
        for method,rows in options.items():
            x=model.tok(prompt(q,prior,rows),return_tensors="pt")
            ids=model.gen.generate(**x,do_sample=False,max_new_tokens=30)
            answer=model.tok.decode(ids[0],skip_special_tokens=True).strip()
            item=dict(question=q["text"],reference=review[k]["reference"],reply=answer)
            key=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()[:16]
            assert key not in packets or packets[key]==item
            outputs[k][method]=key;packets[key]=item
    for name,obj in (("open_blind",dict(sorted(packets.items()))),("open_outputs",outputs)):
        p=D/(name+".json")
        if p.exists():assert read(p)==obj
        else:p.write_text(json.dumps(obj,indent=2)+"\n")
    print(len(outputs),"cases",len(packets),"distinct responses",flush=True)


def grade():
    grades=csv_rows(D/"open_grades.csv")
    packets=read(D/"open_blind.json");assert set(grades)==set(packets)
    outputs=read(D/"open_outputs.json");counts={}
    for method in ("prefix","first_reply","actual","shifted"):
        vals=[grades[row[method]]["verdict"] for row in outputs.values()]
        assert set(vals)<={"full","partial","wrong","abstain"}
        counts[method]={v:vals.count(v) for v in ("full","partial","wrong","abstain")}
    result=dict(inputs={p.name:sha(p) for p in [D/n for n in ("sources.json","open_blind.json","open_outputs.json",
                "open_grades.csv","open_reference.csv","OPEN.md","open_response.py")]},n=len(outputs),counts=counts)
    (D/"open_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(counts)


if __name__=="__main__":
    if sys.argv[1]=="run":prepare()
    else:grade()
