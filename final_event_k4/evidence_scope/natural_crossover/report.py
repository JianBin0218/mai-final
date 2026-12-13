from collections import defaultdict
from statistics import mean
import sys

from select_pairs import HERE, OUT, read, fixed, digest, order
from component_contrasts import ci
from grade_packets import literal_bit


def summarize(records,arm,seed,history):
    grouped=defaultdict(list)
    for case in records:
        seeds=(17,23,41) if seed=="mean" else (seed,)
        by={(r["audio"],r["history"],r["seed"]):r for r in case["rows"] if r["arm"]==arm}
        values=defaultdict(list)
        for s in seeds:
            for h in history:
                clip=[by[a,h,s] for a in (0,1)]
                pos=[literal_bit(r["reply"])==1 for r in clip]
                hit=[literal_bit(r["reply"])==a for a,r in enumerate(clip)]
                values["both_correct"].append(int(all(hit)))
                values["audio_positive_change"].append(int(pos[1])-int(pos[0]))
                predictions=[literal_bit(r["reply"]) for r in clip]
                values["audio_polarity_flip"].append(int(None not in predictions and predictions[0]!=predictions[1]))
                values["accuracy"].append(mean(hit))
                values["no_initial_polarity"].append(mean(literal_bit(r["reply"]) is None for r in clip))
                values["read"].append(mean(r["action"]=="read" for r in clip))
                values["clarify"].append(mean(r["action"]=="clarify" for r in clip))
                values["ms"].append(mean(r["ms"] for r in clip))
                if h!=-1:
                    values["matched_correct"].append(int(hit[h]))
                    values["swapped_correct"].append(int(hit[1-h]))
                    values["swapped_minus_matched"].append(int(hit[1-h])-int(hit[h]))
            if history==(0,1):
                for a in (0,1):
                    raw=[literal_bit(by[a,h,s]["reply"]) for h in (0,1)]
                    z=[value==1 for value in raw]
                    values["prefix_positive_change"].append(int(z[1])-int(z[0]))
                    values["prefix_polarity_flip"].append(int(None not in raw and raw[0]!=raw[1]))
        if history==(0,1):
            values["audio_minus_prefix_flip"]=[mean(values["audio_polarity_flip"])-mean(values["prefix_polarity_flip"])]
        for metric,vs in values.items():
            grouped[metric].append(mean(vs))
    result={}
    for key,vals in grouped.items():
        lo,hi=ci({"pairs":vals})
        result[key]=dict(n_pairs=len(vals),mean=mean(vals),lo=float(lo),hi=float(hi))
    return result


def main(single=None):
    models=("qwen","dasheng","voxtral")
    if single:assert single in models
    media={r["video"]:r for r in read(HERE/"media.json")["clips"]}
    pairs={p["id"]:p for p in read(HERE/"panel.json")["pairs"] if all(media[r["video"]]["status"]=="decoded" for r in p["cases"])}
    reviews=read(HERE/"history_audit.json")
    assert reviews["panel_sha"]==digest(HERE/"panel.json") and reviews["review_sha"]==digest(HERE/"history_review.csv")
    support={(r["pair"],r["side"]):r["support"] for r in reviews["rows"]}
    assert len(support)==2*len(read(HERE/"panel.json")["pairs"])
    both_missing={k for k in pairs if all(support[k,h]=="missing" for h in (0,1))}
    results=[]; paired=[]; decisions=[]
    stamp=order("".join(digest(p) for p in (HERE/"cross_reader.py",HERE/"media.json",HERE/"panel.json",OUT/"frozen.json")))
    for model in ((single,) if single else models):
        data=read(HERE/(model+".json"))
        assert data["model"]==model and data["stamp"]==stamp
        records=data["records"]
        assert len(records)==len(pairs) and {r["id"] for r in records}==set(pairs)
        for r in records:
            assert r["stamp"]==data["stamp"] and pairs[r["id"]]["kind"]==r["kind"]
            expected={(a,h,arm,s) for a in (0,1) for h in (0,1) for arm in ("listen","frozen","topic","fact")
                      for s in ((17,23,41) if arm=="frozen" else (17,))} | {(a,-1,"listen",17) for a in (0,1)}
            actual={(v["audio"],v["history"],v["arm"],v["seed"]) for v in r["rows"]}
            assert actual==expected and len(r["rows"])==len(expected)
            for x in r["rows"]:
                assert x["encoded"]==(x["action"]=="read") and x["ms"]>=0
                if x["arm"]=="listen":
                    assert x["action"]=="read" and x["acoustic_query"]==pairs[r["id"]]["question"]
        for r in records:
            for row in r["rows"]:
                if row["history"]!=row["audio"]:continue
                prior=support[r["id"],row["history"]]
                decisions.append(dict(model=model,pair=r["id"],side=row["audio"],prior=prior,arm=row["arm"],seed=row["seed"],
                                      read=row["action"]=="read",reuse=row["action"]=="reuse",
                                      correct=literal_bit(row["reply"])==row["audio"],ms=row["ms"]))
        sets={"all":records,"neither_prefix_settles":[r for r in records if r["id"] in both_missing]}
        sets.update({k:[r for r in records if r["kind"]==k] for k in sorted({r["kind"] for r in records})})
        for name,group in sets.items():
            if not group:continue
            for arm in ("listen","frozen","topic","fact"):
                for seed in ((17,23,41,"mean") if arm=="frozen" else (17,)):
                    scopes=[("both",(0,1)),("negative",(0,)),("positive",(1,))]
                    if arm=="listen":scopes.append(("empty",(-1,)))
                    for label,history in scopes:
                        summaries=summarize(group,arm,seed,history)
                        results.append(dict(model=model,arm=arm,seed=seed,scope=name,history=label,metrics=summaries))
        for name,group in sets.items():
            if not group:continue
            for arm in ("frozen","topic","fact"):
                for base in (("listen","topic","frozen") if arm=="fact" else ("listen",)):
                    metrics=defaultdict(list)
                    for case in group:
                        field={(r["audio"],r["history"],r["arm"],r["seed"]):r for r in case["rows"]}
                        for population in ("matched","swapped"):
                            for measure in ("read","correct","ms"):
                                def value(method):
                                    seeds=(17,23,41) if method=="frozen" and measure!="ms" else (17,)
                                    vals=[]
                                    for a in (0,1):
                                        h=a if population=="matched" else 1-a
                                        for seed in seeds:
                                            r=field[a,h,method,seed]
                                            vals.append(r["ms"] if measure=="ms" else int(r["action"]=="read") if measure=="read" else int(literal_bit(r["reply"])==a))
                                    return mean(vals)
                                metrics[population,measure].append(value(arm)-value(base))
                    for (population,measure),values in metrics.items():
                        lo,hi=ci({"pairs":values})
                        paired.append(dict(model=model,scope=name,arm=arm,baseline=base,input=population,metric=measure,
                                           n_pairs=len(values),delta=mean(values),lo=float(lo),hi=float(hi)))
    for name,rows in (("history_decisions",decisions),("policy_contrasts",paired),("report",results)):
        inputs={m:digest(HERE/(m+".json")) for m in ((single,) if single else models)}
        if not single:
            for m in models:
                partial=HERE/f"{name}_{m}.json"
                if partial.exists():
                    prior=read(partial)
                    assert prior["inputs"]=={m:inputs[m]} and prior["rows"]==[r for r in rows if r["model"]==m]
        dest=HERE/(name+(("_"+single) if single else "")+".json")
        fixed(dest,dict(labels_sha=digest(HERE/"history_audit.json"),inputs=inputs,rows=rows))
    print(len(pairs),"pairs,",len(results),"model, policy and history comparisons")


if __name__=="__main__":
    main(*sys.argv[1:])
