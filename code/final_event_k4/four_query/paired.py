"""Compare the native paired decisions, averaging all repeats within a source quartet."""
import json
from pathlib import Path
import sys
import numpy as np
K = Path("final_event_k4")
HERE = K/"four_query"
BUILD = HERE/"build"
sys.path.insert(0,str((K/"coupling").resolve()))
from measures import behavioral
from sources import sha, read


def summary(logits):
    v = np.asarray(logits).reshape(-1,4,4,2,2)
    values = behavioral(np.repeat(v[:, :, None], 4, axis=2))
    assert np.array_equal(values["redirect_pair"],values["match_pair"])
    return {k: values[k] for k in ("match_pair","redirect_pair","redirect","both_correct","yes")}


def bootstrap(rows, seed=2026121410):
    keys = list(rows)
    data = np.stack([rows[k] for k in keys],axis=1)
    assert data.ndim==2 and np.isfinite(data).all()
    count = len(data)
    ids = np.random.default_rng(seed).integers(count, size=(20000,count))
    values = data[ids].mean(axis=1)
    q = np.concatenate([data.mean(axis=0,keepdims=True),np.percentile(values,[2.5,97.5],axis=0)],axis=0)*100
    return {k: v.tolist() for k,v in zip(keys,q.T)}


def compare(method, baseline, controls):
    p = method["redirect_pair"]
    rows = {"P":p, "single":method["redirect"], "both":method["both_correct"], "yes":method["yes"],
            "delta_P":p-baseline["redirect_pair"], "delta_M":p-baseline["match_pair"]}
    rows.update({"vs_"+key:p-val["redirect_pair"] for key,val in controls.items()})
    return bootstrap(rows)


def get_dev(model,name,epoch):
    refs = read(BUILD/"reference.json")[model]
    anchors = {k:{f:np.array([r[k][f] for r in refs]) for f in refs[0][k]} for k in refs[0]}
    for arm in ("current","blind"):
        root = BUILD/model/name/arm
        path = root/f"ep{epoch:02}.npz"
        rec = read(root/"trace.json")["records"][epoch]
        assert sha(path)==rec["pred"]
        with np.load(path,allow_pickle=False) as v:
            anchors[arm] = summary(v["logits"])
    return compare(anchors["current"],anchors["Matched"],{k:anchors[k] for k in ("blind","optimal_time_4")})


if __name__ == "__main__":
    m, name, ep = sys.argv[1:]
    for k,v in get_dev(m,name,int(ep)).items():
        print(k," ".join(f"{x:7.2f}" for x in v))
