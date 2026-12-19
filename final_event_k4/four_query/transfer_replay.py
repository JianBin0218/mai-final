"""Replay the separate prospective test on writer-withheld question stems, using only NumPy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import numpy as np
from width_replay import A,HERE,K,MODELS,OUT,SCORE_DIR,load_trial,T,WIDTH,clips
from integrity import verify_sources,check_logits
from rates import columns,summarize,pair_changes,macro,B,FIT_SEED,GROUP_SEED
from measures import BITS
from transfer_sources import PROPOSAL,PLAN,validate,read,sha,N

CONTRASTS = ("vs_frame","values_only","values_minus_keys")


def verify():
    assert sha(PLAN)==PROPOSAL
    design = read(PLAN)
    validate(design)
    meta = read(PLAN.with_name("mixtures.json"))
    assert meta["proposal"]==PROPOSAL and meta["requested"]==N and 0<meta["distinct_pcm"]<=4*N
    omitted = set(meta["excluded"])
    assert omitted<=set(range(N))
    assert [g["index"] for g in meta["groups"]]==[i for i in range(N) if i not in omitted]
    known = set(read(A/"field_history.json")["pcm"])
    for name in ("crowd","field","reply_inputs"):
        known.update(v["pcm"] for v in read(A/(name+".json"))["recordings"])
    known.update(read(HERE/"training_pcm.json").values())
    assert verify_sources()["n"]==320
    known.update(r["pcm"] for g in read(OUT/"mixtures.json")["groups"] for r in g["sources"])
    assert len(known)==meta["prior"]==6300
    hashes,labels,parents,durations = set(),Counter(),[],[]
    mixtures = clips("transfer")
    assert len(set(c["wave"] for c in mixtures))==len(mixtures)==4*(N-len(omitted))
    for g in meta["groups"]:
        group = design["groups"][g["index"]]
        parents.append(group)
        assert g["strict"] and g["gain"]>0
        for r,x in zip(group,g["sources"],strict=True):
            assert r["sha256"]==x["sha256"] and re.fullmatch("[0-9a-f]{64}",x["pcm"])
            assert x["pcm"] not in known|hashes and x["rms"]>0
            assert .299<=x["frames"]/44100<=5 and x["start"]==(220500-x["frames"])//2
            hashes.add(x["pcm"])
            labels[r["target"]]+=1
            durations.append(x["frames"]/44100)
        for i,c in enumerate(g["clips"]):
            assert c["stems"]==[r["stem"] for r in group]
            assert np.array_equal(c["slots"],np.flatnonzero(BITS[i]))
            assert re.fullmatch("[0-9a-f]{64}",c["wave"])
    assert len(hashes)==len(mixtures)
    source = dict(groups=len(parents),excluded=sorted(omitted),n=len(hashes),proposal=PROPOSAL,
                  labels=labels,seconds=np.percentile(durations,[0,25,50,75,100]).tolist())
    return source,parents


def contrasts(scores):
    data = columns(scores)
    p = {k:v["P"] for k,v in scores.items()}
    assert np.array_equal(p["fixed"],data["P"])
    data.update(keys_only=p["keys"]-p["frame"],values_only=p["values"]-p["frame"],
                values_minus_keys=p["values"]-p["keys"],
                interaction=p["fixed"]-p["keys"]-p["values"]+p["frame"],
                in_span_only=p["in_span"]-p["frame"],outside_only=p["outside"]-p["frame"],
                outside_minus_in_span=p["outside"]-p["in_span"],
                residual_interaction=p["values"]-p["outside"]-p["in_span"]+p["frame"])
    assert np.array_equal(data["values_only"]-data["keys_only"],data["values_minus_keys"])
    assert np.array_equal(data["keys_only"]+data["values_only"]+data["interaction"],data["vs_frame"])
    assert np.array_equal(data["outside_only"]+data["in_span_only"]+data["residual_interaction"],data["values_only"])
    return data


def mechanism(intervals):
    return all(intervals[key][1]>0 for key in CONTRASTS)


def evaluate(m,parents):
    values,_,proof = load_trial(m,"transfer")
    base = read(OUT/"transfer"/f"{m}-reference.json")
    assert proof["packet_id"]==base["packet_id"] and proof["device"]==base["device"]
    assert len({v["sha"] for v in proof["files"]["quarter"]})==1
    assert np.all(values["quarter"]==values["quarter"][:,:1])
    data = contrasts(check_logits(values))
    estimates = summarize(data)
    result = dict(estimates=estimates,without_pilot=summarize(data,seeds=slice(1,None)),
                  names=macro(values,parents),pair_changes=pair_changes(values),
                  parameters=12*WIDTH[m],macs=8*WIDTH[m]*T[m])
    # Descriptive after scoring. Reuse the same paired draws for the original Fixed writer.
    # Neither its point estimate nor its interval enters either prospective decision.
    trial = summarize(columns(check_logits(dict(matched=values["matched"],fixed=values["frame"]))))
    result["frame_retention_diagnostic"] = {}
    for mode in ("source","crossed"):
        before = trial[mode]["delta_M"]
        after = estimates[mode]
        assert abs(before[0]+after["vs_frame"][0]-after["delta_M"][0])<1.e-10
        result["frame_retention_diagnostic"][mode] = before
    result["controls_by_name"] = {key:macro(dict(matched=values["matched"],fixed=values[key]),parents)["P"]
                                  for key in ("frame","keys","values","in_span","outside","quarter","original")}
    for name in ("source","crossed"):
        r = estimates[name]
        keys = ("matched_M","matched_P","frame_P","keys_P","values_P","P","in_span_P","outside_P","quarter_P","original_P")
        if name=="source":
            print(m," ".join(f"{key} {r[key][0]:.2f}" for key in keys))
        print(m,name," ".join("%s %+.2f [%+.2f, %+.2f]"%(key,*r[key])
              for key in ("delta_M","delta_P","single",*CONTRASTS)),flush=True)
    return result


def run():
    source,parents = verify()
    models = {m:evaluate(m,parents) for m in MODELS}
    q = models["qwen"]["estimates"]
    result = dict(sources=source,models=models,draws=B,group_seed=GROUP_SEED,fit_seed=FIT_SEED,
                  joint=all(v["estimates"]["passes"] for v in models.values()),
                  joint_crossed=all(v["estimates"]["passes_crossed"] for v in models.values()),
                  mechanism=mechanism(q["source"]),mechanism_crossed=mechanism(q["crossed"]))
    print("Both models",result["joint"],result["joint_crossed"],"Qwen value test",
          result["mechanism"],result["mechanism_crossed"])
    return result


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    result = run()
    if args.out:
        args.out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    else:
        assert read(HERE/"transfer.json")==result
        print("Verified the independent withheld-name study")
