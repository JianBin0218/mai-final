"""Blind target-polarity review of the same 2x2 recording and prefix interventions."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

from select_pairs import HERE, OUT, CACHE, read, fixed, digest, order
from report import summarize, ci, literal_bit

MODELS=("voxtral","qwen","dasheng")
LABELS={"yes":"Yes","no":"No","unclear":"Unclear"}
FIELDS=("accuracy","both_correct","matched_correct","swapped_correct","audio_positive_change",
        "prefix_positive_change","audio_polarity_flip","prefix_polarity_flip","audio_minus_prefix_flip","no_initial_polarity")


def packets(only=None,available=False):
    stem=order("".join(digest(p) for p in (HERE/"cross_reader.py",HERE/"media.json",HERE/"panel.json",OUT/"frozen.json")))
    pairs={p["id"]:p for p in read(HERE/"panel.json")["pairs"]}
    media={r["video"]:r["status"] for r in read(HERE/"media.json")["clips"]}
    expected={k for k,p in pairs.items() if all(media[c["video"]]=="decoded" for c in p["cases"])}
    bank={};groups={}
    for model in ([only] if only else MODELS):
        path=HERE/(model+".json")
        if not path.exists() and available:
            folder=CACHE.parent/"natural_crossover"/stem/model
            records=[read(p) for p in sorted(folder.glob("*.json"))]
        else:
            data=read(path)
            assert data["model"]==model and data["stamp"]==stem
            records=data["records"]
            assert {r["id"] for r in records}==expected
        assert len({r["id"] for r in records})==len(records)
        groups[model]=records
        for record in records:
            k=record["id"];assert k in expected and record["stamp"]==stem and len(record["rows"])==26
            for r in record["rows"]:
                content=dict(question=pairs[k]["question"],reply=r["reply"])
                key=hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()
                assert bank.get(key,content)==content
                bank[key]=content;r["meaning_key"]=key
    return bank,groups


def reviewed():
    path=HERE/"meaning_review.csv"
    if not path.exists():return {}
    with path.open() as f:rows=list(csv.DictReader(f))
    labels={r["id"]:r["polarity"] for r in rows}
    assert len(labels)==len(rows) and set(labels.values())<=LABELS.keys()
    return labels


def run(mode,model=None):
    if mode=="unreviewed":assert model is None
    else:assert mode=="one" and model in MODELS
    bank,groups=packets(model,mode=="unreviewed");labels=reviewed()
    if mode=="unreviewed":
        for k,p in sorted(bank.items()):
            if k not in labels:print(json.dumps(dict(id=k,**p)))
        return
    assert bank.keys()<=labels.keys()
    records=groups[model]
    reviewed_records=[dict(r,rows=[dict(v,reply=LABELS[labels[v["meaning_key"]]]) for v in r["rows"]]) for r in records]
    priors=read(HERE/"history_audit.json")["rows"]
    missing={(r["pair"],r["side"]) for r in priors if r["support"]=="missing"}
    literal=read(HERE/f"report_{model}.json")
    assert literal["inputs"]=={model:digest(HERE/(model+".json"))}
    output=[]
    for row in literal["rows"]:
        scope,hist,arm,seed=(row[k] for k in ("scope","history","arm","seed"))
        if hist not in ("both","empty"):continue
        include=lambda r:scope=="all" or scope==r["kind"] or (scope=="neither_prefix_settles" and all((r["id"],s) in missing for s in (0,1)))
        selected=[r for r in reviewed_records if include(r)]
        raw=[r for r in records if include(r)]
        hs=(0,1) if hist=="both" else (-1,)
        summary=summarize(selected,arm,seed,hs)
        diffs=[];changes=Counter()
        for case in raw:
            ds=[]
            for cell in case["rows"]:
                if cell["arm"]!=arm or cell["history"] not in hs or seed not in ("mean",cell["seed"]):continue
                key=cell["meaning_key"];before=literal_bit(cell["reply"]);after=literal_bit(LABELS[labels[key]])
                ds.append(int(before!=after))
                changes[f"{before}/{after}"]+=1
            assert ds;diffs.append(mean(ds))
        lo,hi=ci({"pairs":diffs})
        output.append(dict(scope=scope,history=hist,arm=arm,seed=seed,polarity_cells=changes,
             changed=dict(mean=mean(diffs),lo=float(lo),hi=float(hi)),metrics={k:v for k,v in summary.items() if k in FIELDS}))
    fixed(HERE/f"meaning_{model}.json",dict(files={p.name:digest(p) for p in
          (HERE/"MEANING.md",HERE/(model+".json"),HERE/f"report_{model}.json",Path(__file__))},
          labels={k:labels[k] for k in sorted(bank)},rows=output))
    print(model,len(records),len(bank),len(output))


if __name__=="__main__":run(*sys.argv[1:])
