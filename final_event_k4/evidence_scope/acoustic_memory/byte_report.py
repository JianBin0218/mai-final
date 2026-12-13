from collections import Counter, defaultdict
from statistics import mean,median
import sys

from memory import HERE, OUT, read, digest, fixed, query
from grade_packets import literal_bit
from component_contrasts import ci


def truth():
    r=read(HERE/"references.json")
    assert r["sample_sha"]==digest(HERE/"sample.json") and r["review_sha"]==digest(HERE/"source_review.csv")
    return {v["key"]:v["meaning"] for v in r["rows"]}


def archive_only():
    refs=truth();frozen=read(HERE/"frozen.json"); a=read(HERE/"archives.json")
    assert a["freeze_sha"]==digest(HERE/"frozen.json") and a["media_sha"]==digest(HERE/"media.json")
    clips={r["video"]:r for r in a["clips"]}
    from intake import CACHE
    sample=read(HERE/"sample.json");src=read(CACHE/"CAP.json")
    assert sample["source_sha"]==digest(CACHE/"CAP.json")
    rows=[]
    for r in sample["cases"]:
        v=r["video"];donor=r["donor"]
        if v not in clips or donor not in clips:continue
        q=src[r["release"]][r["turn"]]["question"]
        def answer(vid):
            from pathlib import Path
            p=Path(clips[vid]["path"]);assert digest(p)==clips[vid]["sha"]
            return query(p.read_bytes(),q,frozen["thresholds"])
        rows.append(dict(key=r["key"],group=r["group"],kind=r["kind"],truth=refs[r["key"]],
                         aligned=answer(v),permuted=answer(donor),write_ms=clips[v]["ms"]))
    aggregates=[]; matched_defaults=[]
    for kind in ("all","sound","music","speech"):
        for group in ("all","narrow","adjacent"):
            subset=[v for v in rows if (kind=="all" or v["kind"]==kind) and (group=="all" or v["group"]==group)]
            if not subset:continue
            for method in ("aligned","permuted"):
                hits=[v for v in subset if v[method] is not None]
                valid=[v for v in hits if v["truth"] in ("yes","no")]
                aggregates.append(dict(kind=kind,group=group,method=method,n=len(subset),hits=len(hits),
                    determinate_hits=len(valid),correct=sum(v[method].lower()==v["truth"] for v in valid),
                    yes_reference=sum(v["truth"]=="yes" for v in valid),no_reference=sum(v["truth"]=="no" for v in valid),
                    correct_yes=sum(v["truth"]=="yes" and v[method]=="Yes" for v in valid),
                    correct_no=sum(v["truth"]=="no" and v[method]=="No" for v in valid)))
            hits=[v for v in subset if v["aligned"] and v["truth"] in ("yes","no")]
            for default in ("yes","no"):
                if not hits:continue
                scores=defaultdict(list)
                for v in hits:
                    scores[v["group"],v["kind"]].append(int(v["aligned"].lower()==v["truth"])-int(default==v["truth"]))
                delta=[z for group_values in scores.values() for z in group_values]
                lo,hi=ci(scores)
                matched_defaults.append(dict(kind=kind,group=group,on_hits_answer=default,n=len(hits),
                                             delta=mean(delta),lo=float(lo),hi=float(hi)))
    obj=dict(hit_matched_defaults=matched_defaults,archive_sha=digest(HERE/"archives.json"),source_sha=digest(HERE/"references.json"),rows=rows,
             mean_write_ms=mean(v["write_ms"] for v in rows),payload_bytes=3,summaries=aggregates)
    fixed(HERE/"header_outcomes.json",obj)
    for v in aggregates:
        if v["group"]=="all" and v["kind"]=="all":print(v,flush=True)
    return obj


def analyze():
    header=archive_only();keys={r["key"]:r for r in header["rows"]}
    output=[]
    for m in ("qwen","dasheng","voxtral"):
        d=read(HERE/(m+".json"));cases=d["cases"]
        assert set(keys)=={r["key"] for r in cases} and len(keys)==len(cases)
        groups=defaultdict(dict)
        for case in cases:
            k=case["key"];h=keys[k];ref=h["truth"];valid=ref in ("yes","no")
            direct=next(r for r in case["rows"] if r["arm"]=="listen")
            for r in case["rows"]:
                arm=r["arm"]
                if arm in ("aligned","permuted","hybrid"):
                    field="aligned" if arm=="hybrid" else arm
                    assert (r["action"]=="archive")==bool(h[field])
                    if r["action"]=="archive":assert r["reply"]==h[field]
                    elif arm!="hybrid":assert r["acoustic_query"]==direct["acoustic_query"] and r["encoded"]
                groups[arm,r["seed"]][k]=dict(ms=r["ms"],read=int(r["action"]=="read"),
                    correct=int(literal_bit(r["reply"])==int(ref=="yes")) if valid else None,
                    equivalent_fallback=int(r["reply"]==direct["reply"]) if arm in ("aligned","permuted") and r["action"]=="read" else None)
        seeds=[groups["frozen",s] for s in (17,23,41)]
        groups["frozen","mean"]={k:{metric:mean(z[k][metric] for z in seeds) if seeds[0][k][metric] is not None else None
                                        for metric in seeds[0][k]} for k in keys}
        for (a,s),by in groups.items():
            assert set(by)==set(keys)
            for scope,eligible in (("all",list(keys)),("aligned_hits",[k for k,v in keys.items() if v["aligned"]]),
                                   *((v,[k for k,h in keys.items() if v in (h["kind"],h["group"],h["truth"])]) for v in ("narrow","adjacent","sound","music","speech","yes","no"))):
                for measure in ("ms","read","correct","equivalent_fallback"):
                    unit=[k for k in eligible if by[k][measure] is not None]
                    if not unit:continue
                    means=dict(n=len(unit),mean=mean(by[k][measure] for k in unit),median=median(by[k][measure] for k in unit))
                    if measure!="equivalent_fallback":
                        baselines=(("listen","aligned","fact","topic","frozen") if a=="hybrid" else
                                   ("listen","permuted","topic","fact","frozen") if a=="aligned" else ("listen",))
                        for b in baselines:
                            baseline=groups[b,"mean" if b=="frozen" and measure!="ms" else 17]
                            diff=defaultdict(list)
                            for k in unit:
                                h=keys[k];diff[h["group"],h["kind"]].append(by[k][measure]-baseline[k][measure])
                            lo,hi=ci(diff)
                            output.append(dict(model=m,arm=a,seed=s,baseline=b,scope=scope,measure=measure,
                                               delta=mean(by[k][measure]-baseline[k][measure] for k in unit),lo=float(lo),hi=float(hi),**means))
                    else:
                        output.append(dict(model=m,arm=a,seed=s,baseline=None,scope=scope,measure=measure,**means))
    amort=[]
    for v in output:
        if (v["arm"],v["baseline"],v["scope"],v["measure"])==("aligned","listen","all","ms"):
            amort.append(dict(model=v["model"],saved_ms=-v["delta"],cpu_write_ms=header["mean_write_ms"],
                              requests_at_observed_mix=header["mean_write_ms"]/-v["delta"] if v["delta"]<0 else None))
    fixed(HERE/"results.json",dict(header_sha=digest(HERE/"header_outcomes.json"),
                                   models={m:digest(HERE/(m+".json")) for m in ("qwen","dasheng","voxtral")},
                                   break_even=amort,rows=output))


if __name__=="__main__":
    {"header":archive_only,"all":analyze}[sys.argv[1]]()
