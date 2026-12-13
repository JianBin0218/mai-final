"""Read the entire prespecified probability stratum directly from immutable inference checkpoints."""
from collections import defaultdict
from pathlib import Path
import json
from statistics import mean, median
import sys

from component_contrasts import ci
from grade_packets import literal_bit
from intake import CACHE, OUT
from review import selected
from trace_cost import ARMS, SEEDS, digest, read, verify


def summarize(pairs):
    values=[a-b for a,b in pairs]
    lo,hi=ci({"probability":values})
    return dict(n=len(values),total=sum(a for a,b in pairs),baseline_total=sum(b for a,b in pairs),
                mean=mean(a for a,b in pairs),median=median(a for a,b in pairs),
                delta=mean(values),lo=float(lo),hi=float(hi),
                improved=sum(v>0 for v in values),decreased=sum(v<0 for v in values))


def analyze(model):
    stamp=digest(OUT/"frozen.json")
    seal=read(OUT/"frozen.json")
    assert all(digest(Path(k))==v for k,v in seal["files"].items())
    data={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test" and r["stratum"]=="probability"}
    assert len(data)==144 and not set(seal["acoustic_ineligible"]).intersection(data)
    src=read(CACHE/"CAP.json");assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    review={r["key"]:r for r in read(OUT/"random_audit.json")["rows"]};assert set(review)==set(data)
    meanings={r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    audio={k for k,x in review.items() if x["domain"]=="AUDIO"}
    simple={k for k in audio if meanings[k]["uncomplicated"]}
    rollout={r["key"] for r in selected("test")}
    media={r["video"]:r for r in read(OUT/"media_all.json")["clips"]}
    cache=CACHE.parent/"scores"/stamp/model
    results=defaultdict(list); hashes={};skips=[]
    for k,s in data.items():
        p=cache/(k+".json")
        r=read(p);hashes[k]=digest(p)
        verify(r,s,src[s["release_id"]],media[s["video"]],k in rollout,stamp)
        n=s["turn"]
        for h in ("human","native"):
            by={(row["arm"],row["seed"]):row for row in r["rows"] if row["history"]==h and row["turn"]==n}
            base=by["listen",17]
            for arm in ARMS:
                seeds=SEEDS if arm=="frozen" else (17,)
                rows=[by[arm,j] for j in seeds]
                variants=[(str(seed),[row]) for seed,row in zip(seeds,rows)]
                if len(rows)>1:variants.append(("mean",rows))
                for seed,subset in variants:
                    for scope in (["all","audio"] if k in audio else ["all"]):
                        prefix=(scope,h,arm,seed)
                        for metric,get in (("read",lambda x:int(x["action"]=="read")),
                                           ("encoded",lambda x:int(x["encoded"])),
                                           ("ms",lambda x:x["ms"])):
                            results[(*prefix,metric)].append((mean(get(x) for x in subset),get(base)))
                        if scope=="audio" and k in simple:
                            b=int(meanings[k]["meaning"]=="yes")
                            correct=lambda x:int(literal_bit(x["reply"])==b)
                            results[(*prefix,"source_polarity")].append((mean(correct(x) for x in subset),correct(base)))
                if h=="human" and arm=="fact" and rows[0]["action"]!="read":
                    skips.append(dict(key=k,domain=review[k]["domain"],required=review[k]["action"],
                                      action=rows[0]["action"],saved_ms=base["ms"]-rows[0]["ms"],
                                      source_polarity=meanings[k]["meaning"] if k in simple else None,
                                      candidate_bit=literal_bit(rows[0]["reply"]),replay_bit=literal_bit(base["reply"])))
        if k in rollout:
            by={a:[x for x in r["rows"] if x["history"]=="rollout" and x["arm"]==a] for a in ARMS}
            for a,seq in by.items():
                assert len(seq)==len(by["listen"])==n+1
                for metric,fn in (("conversation_ms",lambda seq:sum(x["ms"] for x in seq)),
                                  ("conversation_reads",lambda seq:sum(x["action"]=="read" for x in seq)),
                                  ("conversation_encodes",lambda seq:sum(x["encoded"] for x in seq))):
                    results["all","rollout",a,"17",metric].append((fn(seq),fn(by["listen"])))
    summaries=[dict(scope=s,history=h,arm=a,seed=sd,metric=m,**summarize(p))
               for (s,h,a,sd,m),p in sorted(results.items())]
    obj=dict(recordings=len(data),acoustic=len(audio),uncomplicated=len(simple),rollouts=len(set(data)&rollout),
             freeze_sha=stamp,sample_sha=digest(OUT/"sample.json"),source_meanings_sha=digest(OUT/"complete_source_audit.json"),
             random_audit_sha=digest(OUT/"random_audit.json"),checkpoints=hashes,rows=summaries,human_skips=skips)
    dest=OUT/model;dest.mkdir(exist_ok=True)
    target=dest/"probability_outcomes.json"
    if target.exists():assert read(target)==obj
    else:
        part=target.with_suffix(".part");part.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");part.replace(target)
    print(model,len(data),len(audio),len(simple),obj["rollouts"])
    for row in summaries:
        if row["scope"]=="all" and row["history"]=="human" and row["arm"]=="fact":print(row)
        if row["scope"]=="audio" and row["history"]=="human" and row["metric"]=="source_polarity" and row["seed"] in ("17","mean"):print(row)


if __name__=="__main__":analyze(sys.argv[1])
