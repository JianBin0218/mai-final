"""Describe response form on the same published history questions across audio readers."""
from collections import Counter,defaultdict
from pathlib import Path
import re
from statistics import mean
import sys

from component_contrasts import ci
from intake import OUT,CACHE
from shared_gate import write_fixed
from trace_cost import read,digest

BARE=re.compile(r"\s*(yes|no)\s*[.!?]*\s*",re.I)
WH=re.compile(r"^(?:what|who|where|when|why|how)\b",re.I)
AUDITORY=re.compile(r"\b(?:hear|heard|hearing|audible|audio|sound|sounds|noise|noises|music|speaking|voice|voices|saying)\b",re.I)


def run(model,cohort):
    folder=OUT/model
    stamp=digest(OUT/"frozen.json")
    metadata={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    audit={r["key"]:r for r in read(OUT/"complete_audit.json")["rows"]}
    src=read(CACHE/"CAP.json");assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    if cohort=="random":
        base=folder/"probability_outcomes.json"
        manifest=read(base)["checkpoints"];keys=sorted(manifest)
        assert set(keys)=={k for k,r in metadata.items() if r["stratum"]=="probability"} and len(keys)==144
    else:
        assert cohort=="reusable"
        base=folder/"prefix_transfer_reusable.json"
        prior={r["source_key"]:r["prior"] for r in read(base)["rows"]};keys=sorted(prior);assert len(keys)==25
    census=defaultdict(list);total_rows=0
    for key in keys:
        path=CACHE.parent/"scores"/stamp/model/(key+".json")
        if cohort=="random":assert digest(path)==manifest[key]
        case=read(path);m=metadata[key]
        assert case["key"]==key and case["stamp"]==stamp
        pairs=list(zip(src[m["release_id"]][:m["turn"]],case["native_prefix"],strict=True))
        proof={r["row"] for r in audit[key]["evidence"]} if cohort=="reusable" else set()
        for i,(human,(q,answer)) in enumerate(pairs,1):
            assert human["question"]==q
            total_rows+=1
            fields=["all"]
            if WH.search(q):fields.append("wh")
            if WH.search(q) and AUDITORY.search(q):fields.append("wh_auditory_words")
            if i in proof:
                fields.extend(["human_proof","human_proof/"+prior[key]])
            for name in fields:
                census[name].append((key,i,bool(BARE.fullmatch(answer)),bool(BARE.fullmatch(human["answer"]))))
    report={}
    for name,observations in census.items():
        per_source=defaultdict(list)
        for k,_,a,b in observations:per_source[k].append(int(a)-int(b))
        rates=defaultdict(list)
        for k,d in per_source.items():rates[metadata[k]["stratum"]].append(mean(d))
        lo,hi=ci(rates)
        report[name]=dict(turns=len(observations),recordings=len(per_source),bare_model=sum(r[2] for r in observations),
                          bare_human=sum(r[3] for r in observations),equal_recording_weight_delta=mean(mean(d) for d in per_source.values()),
                          ci=[float(lo),float(hi)])
    assert report["all"]["turns"]==total_rows
    write_fixed(folder/f"prefix_form_{cohort}.json",dict(cohort=cohort,model=model,base=digest(base),
           rules=digest(Path(__file__)),stamp=stamp,groups=report,
           note="Bare English yes/no plus optional terminal punctuation. WH is a wording subgroup; an auditory word does not assure audio-only answerability. Human authors could see the video. A recorded model answer was generated with the project prompt. Counts describe response form, not acoustic truth or a causal mediator."))
    print(model,cohort,{k:(v["bare_model"],v["bare_human"],v["turns"]) for k,v in report.items()})


if __name__=="__main__":run(*sys.argv[1:])
