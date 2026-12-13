"""Test the context grader against independent prefix reviews and unqualified whole-recording questions."""
from collections import Counter
import json
import sys

from grade_packets import grade_key
from intake import CACHE, OUT
from reliability import comparison
from shared_gate import write_fixed
from trace_cost import digest,read
from natural_crossover.select_pairs import classify


def compare(model):
    folder=OUT/model
    grades=read(folder/"grades.json")
    assert grades["input_sha256"]==digest(folder/"grade_input.jsonl")
    bank={r["id"]:r for r in grades["scores"]}
    index={(r["key"],r["row"]):r for r in read(folder/"grade_index.json")["rows"]}
    cases={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    native={};source=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    lab={r["key"] for r in read(OUT/"complete_audit.json")["rows"] if r["domain"]=="AUDIO"}
    archive=folder/"sessions.jsonl"
    assert digest(archive)==read(folder/"trace_audit.json")["sessions_sha256"]
    for c in map(json.loads,archive.read_text().splitlines()):
        k=c["key"]
        if k not in lab:continue
        item=cases[k];turn=item["turn"];dialogue=source[item["release_id"]]
        q=dialogue[turn]["question"];prior=[[r["question"],r["answer"]] for r in dialogue[:turn]]
        actual=c["native_prefix"]
        i=next(i for i,r in enumerate(c["rows"]) if r["history"]=="native" and r["arm"]=="listen")
        x=index[k,i]
        key,_=grade_key("context",original=prior,actual=actual,question=q)
        if prior!=actual:
            assert key==x["context"]
            b=bank[key]
        else:
            assert x["context"] is None
            b=dict(label="compatible",both_orders_agree=True)
        native[k]=dict(id=key,question=q,identical=prior==actual,global_property=classify(q),context=b["label"],both_orders_agree=b["both_orders_agree"])
    assert native.keys()==lab
    results={};inputs={}
    for cohort in ("random","reusable"):
        p=folder/("prefix_transfer_"+cohort+".json");inputs[cohort]=digest(p)
        rows=read(p)["rows"];joined=[]
        for r in rows:
            k=r["source_key"];x=native[k];assert x["id"]==r["context_packet"]
            joined.append(dict(key=k,codex=r["context"],phi=x["context"],stable=x["both_orders_agree"],global_property=x["global_property"]))
        metrics={}
        for tag,group in (("all",joined),("both_orders_agree",[r for r in joined if r["stable"]]),("global",[r for r in joined if r["global_property"]])):
            pairs=[(r["codex"],r["phi"]) for r in group]
            metrics[tag]=dict(three_labels=comparison(pairs,len(group)),compatible=comparison([(a=="compatible",b=="compatible") for a,b in pairs],len(group)))
        results[cohort]=dict(rows=joined,metrics=metrics)
    names=("sound","music","speech")
    counts={g:dict(Counter(r["context"] for r in native.values() if r["global_property"] in (names if g=="all" else (g,)))) for g in (*names,"all")}
    write_fixed(folder/"context_validity.json",dict(archive=digest(archive),grades=digest(folder/"grades.json"),
        selector=digest(OUT/"natural_crossover/select_pairs.py"),audits=inputs,reviews=results,
        original_questions=native,global_question_counts=counts,
        note="Global questions use the previously frozen exact parser for unrestricted sound, music or speech presence on the same recording. This sensitivity is lexical and does not establish validity on all remaining forms."))
    print(model,counts)
    for g,data in results.items():print(g,data["metrics"]["all"]["three_labels"])


if __name__=="__main__":compare(sys.argv[1])
