"""Primary human-prefix outcomes independent of the subsequent automatic semantic grader."""
from collections import defaultdict
import json
from statistics import mean
import sys
from component_contrasts import ci
from grade_packets import literal_bit
from intake import OUT
from trace_cost import ARMS,SEEDS,digest,read,run


def main(model):
    folder=OUT/model
    run(model,True)
    trace=read(folder/"trace_audit.json")
    labels={r["key"]:r for r in read(OUT/"complete_audit.json")["rows"]}
    source={r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    groups=defaultdict(dict)
    for case in map(json.loads,(folder/"sessions.jsonl").read_text().splitlines()):
        k=case["key"];lab=labels[k]; acoustic=lab["domain"]=="AUDIO";g=source.get(k)
        assert acoustic==(g is not None)
        by={(r["arm"],r["seed"]):r for r in case["rows"] if r["history"]=="human"}
        for arm in ARMS:
            seeds=SEEDS if arm=="frozen" else (17,)
            records=[by[arm,s] for s in seeds]
            for s,sel in [(str(i),[r]) for i,r in zip(seeds,records)]+([("mean",records)] if len(seeds)>1 else []):
                metrics={"read":mean(r["action"]=="read" for r in sel),"ms":mean(r["ms"] for r in sel)}
                if acoustic:
                    if g["uncomplicated"]:
                        metrics["polarity"]=mean(literal_bit(r["reply"])==int(g["meaning"]=="yes") for r in sel)
                    if lab["action"]=="REUSE":metrics["supported_skip"]=mean(r["action"]=="reuse" for r in sel)
                    if lab["action"] in ("NEW","DETAIL"):metrics["unsupported_skip"]=mean(r["action"]=="reuse" for r in sel)
                    if lab["action"]=="UNCLEAR":metrics["asks"]=mean(r["action"]=="clarify" for r in sel)
                for scope in (("all","acoustic") if acoustic else ("all",)):
                    for name,value in metrics.items():
                        groups[arm,s,scope,name][k]=value
    result=[]
    for (arm,s,scope,name),vals in groups.items():
        base=groups["listen","17",scope,name];assert set(vals)==set(base)
        ds=defaultdict(list)
        for k,v in vals.items():ds[labels[k]["stratum"]].append(v-base[k])
        lo,hi=ci(ds)
        result.append(dict(arm=arm,seed=s,scope=scope,metric=name,n=len(vals),total=sum(vals.values()),mean=mean(vals.values()),
                           delta=mean(vals[k]-base[k] for k in vals),lo=float(lo),hi=float(hi)))
    assert trace["recordings"]==len(labels)==432 and len(source)==186
    obj=dict(stamp=trace["stamp"],sessions_sha=trace["sessions_sha256"],source_sha=digest(OUT/"complete_source_audit.json"),
             labels_sha=digest(OUT/"complete_audit.json"),rows=result)
    p=folder/"human_observer_endpoints.json"
    if p.exists():assert read(p)==obj
    else:
        stage=p.with_suffix(".part");stage.write_text(json.dumps(obj,indent=2)+"\n");stage.replace(p)
    for r in result:
        if r["scope"]=="acoustic" and r["seed"]=="17" and r["arm"]=="fact":print(r)


if __name__=="__main__":main(sys.argv[1])
