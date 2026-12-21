"""Move predictions and their provenance into the public replay set. Never export recordings."""
from pathlib import Path
import argparse
import json
import shutil
import numpy as np
from cohorts import (K, HERE, BUILD, SPLITS, quartets, questions, digest, read, sha, score_path,
                     get_scores, write_scores)
from anchors import load, dev_diagonal
from selection import (ARMS, MODELS, SEEDS, EPOCHS, PILOTS, identify, validate, choice, select)
from sources import save
from write_fixed import records
from prototype import predict
from measures import BITS

OUT = HERE/"evidence"


def copy_verified(src,dst,stamp):
    assert sha(src)==stamp
    dst.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,dst)
    assert sha(dst)==stamp


def training(m):
    """Include scores for all screened checkpoints, including endpoints that missed the target."""
    assert choice(m)==select(m)
    data = {}
    traces = {}
    for name in ("frame",*PILOTS):
        for arm in ("blind","current"):
            root = BUILD/m/name/arm
            info = read(root/"trace.json")
            traces[name+"_"+arm] = info
            for row in info["records"]:
                if "pred" not in row:
                    continue
                key = f'ep{row["epoch"]:02}'
                path = root/(key+".npz")
                assert sha(path)==row["pred"] and sha(path.with_suffix(".pt"))==row["checkpoint"]
                with np.load(path,allow_pickle=False) as scores:
                    data[name+"_"+arm+"_"+key] = scores["logits"]
            if arm=="current":
                paths = list(root.glob("cue*.npz"))
                assert len(paths)==1
                path = paths[0]
                meta = read(path.with_suffix(".json"))
                assert sha(path)==meta["logits"]
                traces[name+"_intervention"] = meta
                with np.load(path,allow_pickle=False) as scores:
                    data[name+"_intervention"] = scores["logits"]
    jobs = []
    for arm in ARMS:
        for seed in SEEDS:
            name,ep,tag = identify(m,seed,arm)
            _,row = validate(m,seed,arm)
            root = BUILD/m/name/tag
            with np.load(root/f"ep{ep:02}.npz",allow_pickle=False) as scores:
                data[f"trained_{arm}_{seed}"] = scores["logits"]
            info = read(root/"trace.json")
            job = dict(arm=arm,seed=seed,name=name,epoch=ep,fit=info)
            if arm=="fixed":
                src = root/f"files{ep:02}"/"compiled.npz"
                stamp = read(src.parent/"dev.json")["shared"]
                copy_verified(src,OUT/"writers"/f"{m}-{seed}.npz",stamp)
                job["writer"] = stamp
            jobs.append(job)
    root = BUILD/m
    source = {name:read(root/(name+".json")) for name in ("packets","extra","varied")}
    proof = dict(model=m,inputs=source,pilots=traces,selection=choice(m),training=jobs)
    write_scores(OUT/(m+"-development.npz"),data,proof)
    name,ep,_ = identify(m,17,"fixed")
    src = root/name/f"timing{ep:02}.json"
    timed = read(src)
    assert timed["model"]==m and len(timed["measurements"])==128
    copy_verified(src,OUT/(m+"-time.json"),sha(src))


def collect(m,split):
    raw = records(m,split)
    groups = quartets(split)
    n = len(groups)
    packet_id = digest(raw)
    values = load(m,split,raw)
    if split=="dev":
        values["development_diagonal"] = dev_diagonal(m)
    jobs = []
    for arm in ARMS:
        outputs = []
        for seed in SEEDS:
            pred,proof = get_scores(score_path(m,split,arm,seed))
            name,ep,tag = identify(m,seed,arm)
            assert proof["job"]==dict(model=m,arm=arm,seed=seed,split=split,name=name,epoch=ep)
            _,row = validate(m,seed,arm)
            if arm=="current":
                assert proof["source"]==packet_id and proof["checkpoint"]==row["checkpoint"]
                score = pred["intervention"]
                assert np.array_equal(score[:,:,0],pred["fixed"])
            else:
                info = proof["files"]
                assert info["checkpoint"]==row["checkpoint"] and info["source"]==packet_id
                assert info["examples"]==4*n and info["bytes"]==raw.shape[1]
                folder = BUILD/m/name/tag/f"files{ep:02}"
                assert sha(folder/"compiled.npz")==info["shared"]
                if arm=="fixed":
                    assert sha(OUT/"writers"/f"{m}-{seed}.npz")==info["shared"]
                for k,receipt in info["outputs"].items():
                    path = folder/f"{split}-{k}.bin"
                    assert sha(path)==receipt["sha"] and path.stat().st_size==raw.nbytes==receipt["actual_bytes"]
                score = pred["fixed"]
                if arm=="fixed" and seed==17:
                    for k,v in pred.items():
                        if k!="fixed":
                            values["pilot_"+k] = v.reshape(n,1,4,4,2,2)
            outputs.append(score.reshape(n,4,*score.shape[1:]))
            jobs.append(proof)
        key = "intervention" if arm=="current" else arm
        values[key] = np.stack(outputs,axis=1)
    proof = dict(model=m,split=split,groups=n,shape="quartet, fit, clip, [initial], target, [cue], layout, A/B",
                 seeds=list(SEEDS),jobs=jobs,packet_id=packet_id,bytes=raw.shape[1],
                 waves=[[c["wave"] for c in g["clips"]] for g in groups])
    if split!="unseen":
        proof["classifier"] = {}
        for expanded in (False,True):
            key = "centroid_expanded" if expanded else "centroid"
            z,pred,cut = predict(m,raw,questions(split),expanded)
            proof["classifier"][key] = dict(scores=z.tolist(),threshold=cut)
            values[key] = pred.reshape(n,1,4,4,2,2)
    if split=="fresh":
        proof["strict"] = [g["strict"] for g in groups]
        proof["encoding"] = read(BUILD/"fresh"/m/"encoding.json")
        assert proof["encoding"]["frames_sha"]==packet_id
    path = OUT/f"{m}-{split}.npz"
    write_scores(path,values,proof)
    print(m,split,n,len(values),"arrays",path.stat().st_size,"bytes",sha(path),flush=True)


def sources():
    from new_audio import PROPOSAL
    decision = read(BUILD/"screen.json")
    assert decision["advance"]
    copy_verified(BUILD/"screen.json",OUT/"screen.json",sha(BUILD/"screen.json"))
    copy_verified(BUILD/"proposed.json",OUT/"parents.json",PROPOSAL)
    meta = BUILD/"fresh/waves.json"
    assert read(meta)["proposal"]==PROPOSAL
    copy_verified(meta,OUT/"mixtures.json",sha(meta))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=MODELS)
    p.add_argument("split",nargs="*",default=[])
    p.add_argument("--training",action="store_true")
    args = p.parse_args()
    if args.training or not args.split:
        training(args.model)
    for split in args.split or SPLITS:
        assert split in SPLITS
        if split=="fresh":
            sources()
        collect(args.model,split)
