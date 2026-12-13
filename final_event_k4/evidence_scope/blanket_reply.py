"""Sensitivity of literal polarity and explicit-cache hits to observed generic refusals beginning with No."""
import json
from collections import Counter, defaultdict
from statistics import mean

from grade_packets import literal_bit
from intake import OUT
from shared_gate import write_fixed
from trace_cost import read, digest, SEEDS

# Only these complete, question-independent strings were audited. Similar-sounding contentful negatives stay eligible.
REFUSALS = {"no the available evidence cannot answer it",
            "no the available evidence cannot answer the question",
            "no the available evidence does not answer the question"}


def blanket(text):
    import re
    return " ".join(re.findall(r"[a-z0-9]+",text.lower())) in REFUSALS


def summarize(model,source):
    folder=OUT/model
    archive=folder/"sessions.jsonl"
    stamp=digest(archive)
    assert stamp==read(folder/"trace_audit.json")["sessions_sha256"]
    cases={r["key"]:r for r in map(json.loads,archive.read_text().splitlines())}
    assert len(cases)==432
    groups=defaultdict(Counter)
    references=defaultdict(list)
    for key,obs in source.items():
        bit=int(obs["meaning"]=="yes")
        for row in cases[key]["rows"]:
            if row["history"] not in ("human","native"):continue
            group=(row["history"],row["arm"],row["seed"])
            old=int(literal_bit(row["reply"])==bit)
            abstain=blanket(row["reply"])
            tab=groups[group];tab["n"]+=1;tab["literal_correct"]+=old
            tab["explicit_refusal"]+=abstain;tab["correct_removing_blanket_credit"]+=old and not abstain
            if abstain:references["/".join(map(str,group))].append(key)
    rows=[]
    for (history,arm,seed),counts in groups.items():
        assert counts["n"]==124
        rows.append(dict(history=history,arm=arm,seed=str(seed),**counts))
    for history in ("human","native"):
        same=[groups[history,"frozen",s] for s in SEEDS]
        rows.append(dict(history=history,arm="frozen",seed="mean",
            **{k:mean(x[k] for x in same) for k in same[0]}))
    witnesses=OUT/"answer_support"/("primary_"+model+".json")
    transfer=read(witnesses);assert transfer["sessions"]==stamp
    native=[]
    for hit in transfer["hits"]:
        key=hit["key"]
        if hit["prefix"]!="native" or key not in source:continue
        prefix=cases[key]["native_prefix"]
        screened=[i for i in hit["facts"] if blanket(prefix[i-1][1])]
        native.append(dict(key=key,cited=hit["facts"],blanket=screened,
                           only_blanket=len(screened)==len(hit["facts"]),
                           agrees=hit["answer"]==source[key]["meaning"]))
    return dict(archive=stamp,witness_sha=digest(witnesses),rows=rows,keys=dict(references),cached=native)


if __name__=="__main__":
    file=OUT/"complete_source_audit.json"
    source={r["key"]:r for r in read(file)["rows"] if r["uncomplicated"]}
    assert len(source)==124
    models={m:summarize(m,source) for m in ("qwen","dasheng","voxtral")}
    write_fixed(OUT/"blanket_reply.json",dict(source=digest(file),phrases=sorted(REFUSALS),
        note="Post-hoc exact-string sensitivity on the original 124 determinate-polarity questions. Keep all denominators and other replies fixed. This does not detect all semantic abstentions. Cached refers to the separate conservative explicit-audibility rule and model-generated histories.",models=models))
    for m,v in models.items():
        for r in v["rows"]:
            if r["history"]=="human" and r["arm"] in ("fact","listen"):print(m,r)
        print(m,"native cache hits supported only by a blanket refusal",sum(x["only_blanket"] for x in v["cached"]),"/",len(v["cached"]))
