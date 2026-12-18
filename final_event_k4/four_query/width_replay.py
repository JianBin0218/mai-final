"""Exploratory follow-up on input width. CPU analysis of the bytes actually read by the model."""
import argparse
from pathlib import Path
import json
import numpy as np
from cohorts import K,HERE,get_scores,read,sha
from selection import MODELS,SEEDS
from rates import columns,summarize,B,GROUP_SEED,FIT_SEED
from integrity import check_logits,OUT,WIDTH,T
from anchors import item
from measures import BITS
from ingestion import audit

A = K/"reuse"
COHORTS = {"fresh":80,"unseen":64,"repeat":128,"novel":64,"transfer":80}
SCORE_DIR = OUT/"width"


def arms(split):
    if split=="transfer":
        return ("frame","keys","values","full_width","in_span","outside","quarter")
    if split in ("fresh","unseen"):
        return ("frame","keys","values","full_width")
    return ("frame","full_width")


def clips(split):
    if split=="fresh":
        groups = [g["clips"] for g in read(OUT/"mixtures.json")["groups"]]
    elif split=="transfer":
        meta = read(OUT/"transfer/mixtures.json")
        groups = [g["clips"] for g in meta["groups"]]
    elif split=="unseen":
        groups = [g["clips"][::2] for g in read(A/"rendered.json")[split]]
    else:
        groups = [g["clips"] for g in read(A/"reserve_waves.json")["parts"][split]]
    assert len(groups)+(len(meta["excluded"]) if split=="transfer" else 0)==COHORTS[split]
    for g in groups:
        assert len(g)==4 and np.array_equal([c["bits"] for c in g],BITS)
        assert all(c["stems"]==g[0]["stems"] and len(set(c["stems"]))==4 for c in g)
    return [c for g in groups for c in g]


def study_id(m,split,items):
    return dict(model=m,split=split,n=len(items),methods=list(arms(split)),seeds=list(SEEDS),
        waves=[c["wave"] for c in items],bytes=8*WIDTH[m],frames=T[m],
        revision=read(K/"coupling/fit_design.json")["revisions"][m],
        writers=[sha(OUT/"writers"/f"{m}-{s}.npz") for s in SEEDS],
        bank=sha(A/m/"frame_pca.npz"))


def baselines(m,split,items):
    if split=="transfer":
        values,ref = get_scores(OUT/"transfer"/f"{m}-reference.npz")
        assert set(values)=={"matched","original"} and ref["identity"]==study_id(m,split,items)
        assert ref["proposal"]==sha(OUT/"transfer/parents.json")
        assert ref["training"]==sha(K/f"coupling/{m}/fit/complete.json")
        assert values["matched"].shape==(len(items)//4,len(SEEDS),4,4,4,2,2)
        assert values["original"].shape==(len(items)//4,1,4,4,2,2)
        assert all(v.dtype==np.float32 for v in values.values())
        return values,None
    if split in ("fresh","unseen"):
        values,info = get_scores(OUT/f"{m}-{split}.npz")
        assert [v for g in info["waves"] for v in g]==[c["wave"] for c in items]
        return dict(matched=values["matched"],archived=values["fixed"]),info
    groups = []
    for i in range(COHORTS[split]):
        x = item(A/m/"reserve_write",f"{split}-{i:03d}")["clips"]
        assert [c["wave"] for c in items[4*i:4*i+4]]==[v["wave"] for v in x]
        groups.append(np.asarray([v["answers"]["matched"] for v in x],np.float32).swapaxes(0,1))
    return dict(matched=np.stack(groups)),None


def load_trial(m,split):
    items = clips(split)
    scores,meta = get_scores(SCORE_DIR/f"{m}-{split}.npz")
    proof = meta["ingestion"]
    assert proof["identity"]==study_id(m,split,items)
    assert set(scores)==set(arms(split))==set(proof["files"])
    assert meta["read_order"]==list(arms(split)) and meta["calls_per_request"]==1
    assert len(set(proof["identity"]["waves"]))==len(items)
    for key,x in scores.items():
        assert x.shape==(len(items)//4,len(SEEDS),4,4,2,2)
        assert x.dtype==np.float32 and np.isfinite(x).all()
        records = proof["files"][key]
        assert len(records)==len(SEEDS) and all(
            len(v["sha"])==64 and v["bytes"]==len(items)*8*WIDTH[m] for v in records)
    old,info = baselines(m,split,items)
    joined = {**old,"fixed":scores["full_width"],**{k:v for k,v in scores.items() if k!="full_width"}}
    return joined,info,proof


def evaluate(m,split):
    joined,info,proof = load_trial(m,split)
    computed = check_logits(joined)
    data = columns(computed)
    if "keys" in computed:
        x,y = computed["keys"]["P"],computed["values"]["P"]
        base = computed["frame"]["P"]
        new = computed["fixed"]["P"]
        data.update(keys_only=x-base,values_only=y-base,interaction=new-x-y+base)
        assert np.array_equal(data["keys_only"]+data["values_only"]+data["interaction"],data["vs_frame"])
    estimates = summarize(data)
    result = dict(estimates=estimates,parameters=12*WIDTH[m],macs=8*WIDTH[m]*T[m])
    if info is not None:
        # Repeating the encoder on a different GPU can slightly alter the four-bit reference.
        entries = [v for v in info["jobs"] if v["job"]["arm"]=="fixed"]
        assert [v["job"]["seed"] for v in entries]==list(SEEDS)
        same = [v["files"]["outputs"]["fixed"]["sha"]==w["sha"] for v,w in zip(
                entries,proof["files"]["frame"],strict=True)]
        match = proof["packet_id"]==info["packet_id"]
        if match:
            assert all(same)
        x,y = joined["archived"],joined["frame"]
        result["reference"] = dict(same_packet=match,same_files=same,
            changed=int(((x[...,1]>x[...,0])!=(y[...,1]>y[...,0])).sum()),decisions=x.size//2)
    r = estimates["source"]
    print(m,split,"  ".join(f"{k} {r[k][0]:.2f}" for k in
        ("matched_M","frame_P","keys_P","values_P","P","delta_M","vs_frame","interaction") if k in r),
          "passes",estimates["passes"],flush=True)
    return result


def continue_test(models):
    return (models["qwen"]["unseen"]["estimates"]["source"]["vs_frame"][0]>0 and
            all(models[m]["fresh"]["estimates"]["source"]["delta_M"][0]>=-5 for m in MODELS))


def run(initial_only=False):
    results = {m:{s:evaluate(m,s) for s in ("fresh","unseen")} for m in MODELS}
    follow = continue_test(results)
    print("Use the two historical transfer cohorts",follow,flush=True)
    if follow and not initial_only:
        for m in MODELS:
            for split in ("repeat","novel"):
                results[m][split] = evaluate(m,split)
    return dict(models=results,follow=follow,draws=B,group_seed=GROUP_SEED,fit_seed=FIT_SEED,
                ingestion={m:audit(m) for m in MODELS})


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--initial",action="store_true",help="Recompute the first two cohorts and show the decision")
    mode.add_argument("--out",type=Path)
    args = parser.parse_args()
    result = run(args.initial)
    if args.out:
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False,sort_keys=True)+"\n")
    elif not args.initial:
        assert result==read(HERE/"width.json")
        print("Verified all full-width results")
