"""Pool audited endpoints by recording for the paper while preserving within-stratum paired resampling."""
from collections import defaultdict
from hashlib import sha256
import json
from statistics import mean,median

from analyze_natural import ARMS, SEEDS, labels, rates
from component_contrasts import ci
from history_effect import report as history_effect
from observer_endpoints import main as observer_endpoints
from changed_replies import compare_graders
from shared_gate import summarize as shared_gate, compare as compare_gates
from intake import OUT
from random_outcomes import analyze as probability_outcomes

MODELS=("qwen","dasheng","voxtral")
METRICS=("audio_binary","strict_literal","audio_semantic","open_full","open_partial","open_ungradable",
         "compatible_audio_semantic","human_meaning_binary","ref_correct","grounded_reuse","false_reuse",
         "unnecessary_read","ambiguity_clarify","read","encode","ms")


def digest(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())


def paired(arm,base,items,metric):
    groups=defaultdict(list);actual=[];replay=[]
    for k in arm:
        a,b=arm[k][metric],base[k][metric]
        if a is None or b is None:continue
        groups[items[k]["stratum"]].append(a-b)
        actual.append(a);replay.append(b)
    if not actual:return None
    lo,hi=ci(groups)
    return dict(n=len(actual),mean=mean(actual),median=median(actual),baseline=mean(replay),
                delta=mean(actual)-mean(replay),lo=float(lo),hi=float(hi))


def extract(model,assessment,items):
    d=OUT/model
    verify=read(d/"trace_audit.json");assert verify["recordings"]==verify["eligible"]==len(items)
    assert verify["sessions_sha256"]==digest(d/"sessions.jsonl")
    g=read(d/"grades.json");assert g["input_sha256"]==digest(d/"grade_input.jsonl")
    idx=read(d/"grade_index.json");assert idx["stamp"]==verify["stamp"]
    grades={r["id"]:r for r in g["scores"]}
    index={(v["key"],v["row"]):v for v in idx["rows"]}
    groups=defaultdict(dict)
    for line in (d/"sessions.jsonl").open():
        case=json.loads(line);k=case["key"];n=items[k]["turn"];label=assessment[k]
        if label["domain"]!="AUDIO":continue
        for i,r in enumerate(case["rows"]):
            if r["turn"]!=n:continue
            ix=index[k,i]
            v=rates(r,label,ix,grades,r["history"])
            v["strict_literal"]=v["audio_binary"] if "uncomplicated_bit" in label else None
            groups[r["history"],r["arm"],r["seed"]][k]=v
    for history in ("human","native"):
        rr=[groups[history,"frozen",s] for s in SEEDS]
        assert set(rr[0])==set(rr[1])==set(rr[2])
        groups[history,"frozen","mean"]={k:{m:mean(v[k][m] for v in rr) if rr[0][k][m] is not None else None
                                                    for m in METRICS} for k in rr[0]}
    result=[]
    for (hist,arm,seed),records in groups.items():
        baseline=groups[hist,"listen",17];assert set(records)==set(baseline)
        for subset in ("all_acoustic","probability_only"):
            filt={k:v for k,v in records.items() if subset=="all_acoustic" or items[k]["stratum"]=="probability"}
            for m in METRICS:
                observed=[v[m] for v in filt.values() if v[m] is not None]
                if not observed:continue
                pair=paired(filt,baseline,items,m)
                # Direct replay cannot claim a selected antecedent; retain its competitors' marginal rate.
                result.append(dict(history=hist,arm=arm,seed=seed,sample=subset,metric=m,n=len(observed),
                                   mean=mean(observed),median=median(observed),paired=pair))
    return dict(inputs={n:digest(d/n) for n in ("sessions.jsonl","trace_audit.json","grade_index.json","grades.json")},
                rows=result)


def main():
    items={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    assessment=labels()["complete_blind_review"]
    assert set(items)==set(assessment) and len(items)==432
    for model in MODELS:
        probability_outcomes(model)
        history_effect(model)
        observer_endpoints(model)
        compare_graders(model)
        shared_gate(model)
    compare_gates()
    models={m:extract(m,assessment,items) for m in MODELS}
    obj=dict(source="complete_blind_review",labels_hash=digest(OUT/"complete_audit.json"),
             source_meaning_hash=digest(OUT/"complete_source_audit.json"),models=models)
    path=OUT/"paper_outcomes.json";stage=path.with_suffix(".part")
    stage.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");stage.replace(path)
    print("Verified human, shared-native and rollout estimates from all three readers",flush=True)


if __name__=="__main__":main()
