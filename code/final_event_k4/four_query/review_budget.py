"""Trace training exposures from the frozen source manifests to each fitted writer.

The archive covers audio identity, the common training rule and actual elapsed
times. The older selectors did not save CUDA permutations. Sharing a rule and
seed does not require numerical identity between runtimes or devices.
"""
import sys
import numpy as np
from budget_audio import EXPANDED,SHAPE
from budget_design import (K,HERE,OUT,SEEDS,CORPORA,STOPS,MODELS,PROTOCOL,PILOT,read,sha,freeze,
                           inputs,variant,selected,check_snapshot,get_scores)
Q=HERE/"evidence"


def wave_files():
    return [OUT/f"train-{c}.json" for c in CORPORA]+[K/"waveform_sha256.json",
            K/"coupling/mixtures.json",K/"coupling/training.json",HERE/"training_sources.json"]


def wave_audit(m):
    hist=read(Q/f"{m}-development.json")
    encoder=read(OUT/f"{m}-encoder.json")
    assert list(SHAPE[m])==encoder["shape"] and encoder["program"]==sha(HERE/"budget_audio.py")
    assert read(K/"coupling/fit_design.json")["revisions"][m]==encoder["revision"]
    train=read(K/"coupling/training.json")
    esc=read(K/"waveform_sha256.json")["esc"]
    expected=dict(original=[esc[c["path"]] for c in train],
                  dev=[c["wave"] for g in read(K/"coupling/mixtures.json")["FSD"][:32] for c in g["clips"][::2]])
    assert len(expected["original"])==hist["inputs"]["packets"]["train"]["n"]==192
    assert len(expected["dev"])==hist["inputs"]["packets"]["dev"]["n"]==128
    sources=read(HERE/"training_sources.json")
    assert len(sources["groups"])==288 and sources["distinct"]==841
    for c in CORPORA:
        f=OUT/f"train-{c}.json"
        proof=hist["inputs"]["extra" if c=="wider" else c]["inputs"]
        assert sha(f)==EXPANDED[c][1]==proof["waves"]
        assert proof["sources"]==sha(HERE/"training_sources.json")
        mixes=read(f)
        assert [z["index"] for z in mixes]==list(range(192))*6
        for i,r in enumerate(mixes):
            j=r["index"]
            src=sources["groups"][i//4]
            assert j//4==r["template"]==src["template"]
            assert [a["category"] for a in src["sources"]]==[q["category"] for q in train[j]["questions"]]
            assert ("intervals" in r)==(c=="varied")
            assert r["name"]==f"{i//4:03d}-{(i//2)%2}{i%2+2}.wav"
        expected[c]=[z["wave"] for z in mixes]
    for split,keys in expected.items():
        actual=[w for k,block in sorted(encoder["files"].items())
                    if k.startswith(split+"-") for w in block["waves"]]
        assert actual==keys
    for a in ("fixed","current"):
        fits=[v for v in hist["training"] if v["arm"]==a]
        assert [s["seed"] for s in fits]==list(SEEDS)
        for fit in fits:
            cfg=fit["fit"]["settings"]
            assert fit["epoch"]==2 and cfg["batch"]==24 and cfg["epochs"]==6
            assert cfg["seed"]==fit["seed"] and cfg["extra"] and cfg["varied"]
            if a=="fixed":
                assert fit["writer"]==sha(Q/f"writers/{m}-{fit['seed']}.npz")
    return {k:len(a) for k,a in expected.items()}


def inventory(m):
    """Historical wall time includes development scoring and excludes model loading."""
    hist=read(Q/f"{m}-development.json")
    config=selected(m)
    records=[]
    def record(method,seed,corpus,epoch,seconds,devices,peak):
        original=method=="matched"
        batch=4 if original else 24
        items=192 if original else 1344
        n=items*4*epoch
        records.append(dict(method=method,seed=seed,corpus=corpus,epoch=epoch,batch=batch,
            mixtures=items,exposures=n,updates=n//batch,seconds=seconds,devices=devices,peak_MiB=peak))
    hp=inputs(m)
    for s in SEEDS:
        old=read(K/f"coupling/{m}/fit/{s}/matched.json")
        assert len(old["losses"])==384
        record("matched",s,"original",2,old["elapsed"],[],None)
        for k in ("equal","selected"):
            c,ep=("varied",2) if k=="equal" else variant(config)
            p=check_snapshot(m,c,s,ep,hp)
            record(k,s,c,ep,p["elapsed"],[t["device"] for t in p["devices"]],p["peak_MiB"])
        for role,kind in (("fixed","fixed"),("cued","current"),("tuned","current")):
            old_fit,=[r for r in hist["training"] if r["seed"]==s and r["arm"]==kind]
            tr=old_fit["fit"]
            ep=2
            if role!="fixed":
                _,proof=get_scores(OUT/m/f"{role}-{s}.npz")
                ep=proof["epoch"]
                if ep!=2:
                    tr=proof["trace"]
                assert proof["checkpoint"]==tr["records"][ep]["checkpoint"]
            row=tr["records"][ep]
            record(role,s,"varied",ep,row["elapsed"],[tr["device"]],row["peak_MiB"])
    stats={}
    for method in ("matched","equal","selected","fixed","cued","tuned"):
        fits=[r for r in records if r["method"]==method]
        assert len(fits)==6
        shared={k:fits[0][k] for k in ("epoch","batch","mixtures","exposures","updates","corpus")}
        assert all(all(x[k]==v for k,v in shared.items()) for x in fits)
        if method in ("equal","fixed","cued"):
            assert shared["exposures"]==10752 and shared["updates"]==448
        stats[method]=dict(**shared,own_pilot_options=8 if method in ("fixed","selected","tuned") else 0,
                           median_seconds=float(np.median([x["seconds"] for x in fits])),
                           devices=sorted({dev for x in fits for dev in x["devices"]}))
    pilots={}
    for method,d in config.items():
        assert len(d["candidates"])==8
        pilots[method]=dict(selected=list(variant(config,method)),candidates=d["candidates"])
    return dict(waves=wave_audit(m),recipes=stats,observations=records,selection=pilots)


def report():
    from review_lock import verify
    return dict(protocol=PROTOCOL,lock=verify("controlled"),models={m:inventory(m) for m in MODELS})


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in ([],["complete"])
    for m in MODELS:
        print(m,wave_audit(m))
    if len(sys.argv)>1:
        outcome=report()
        freeze(OUT/"budget.json",outcome)
        for m,u in outcome["models"].items():
            for k,r in u["recipes"].items():
                print(m,k,r["corpus"],r["epoch"],r["updates"],r["exposures"],round(r["median_seconds"],1))
