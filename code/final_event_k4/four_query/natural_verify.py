"""Second calculation from the standalone A/B archives, independent of the scoring modules."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np


def measures(rows, tag, ab):
    # Keep A on a tie. Record axes are file, fit, [writing stem], question, layout, response.
    yes = np.stack((ab[...,0,0] >= ab[...,0,1], ab[...,1,1] > ab[...,1,0]),-1)
    free = tag!="matched"
    if free:
        yes = np.repeat(yes[:,:,None], 4, axis=2)
    result = {k:[] for k in ("match","redirect","match_pair","redirect_pair")}
    if free:
        result.update(hit=[], false_positive=[])
    for row, pred in zip(rows,yes,strict=True):
        y = np.asarray(row["bits"],bool)
        assert y.shape==(4,) and sum(y)==2
        stat = {k:[] for k in result}
        for pos in np.flatnonzero(y):
            for neg in np.flatnonzero(~y):
                for first in sorted({0,1,2,3}-{pos,neg}):
                    for k,i,j in (("match",pos,neg),("redirect",first,first)):
                        a,b = pred[:,i,pos], ~pred[:,j,neg]
                        stat[k+"_pair"].append(a&b)
                        stat[k].extend((a,b))
                    if free:
                        stat["hit"].append(a)
                        stat["false_positive"].append(~b)
        for k in stat:
            result[k].append(np.mean(stat[k],axis=(0,2)))
    return {k:np.stack(x) for k,x in result.items()}


def check_subset(ids, mask, config, rates, truth, errors=None):
    # Expand multiplicities back to recordings before computing any averages.
    keep = [key for key,k in zip(ids,mask,strict=True) if k]
    order = sorted(set(keep))
    reps = config["n"]
    g = len(order)
    draws = np.random.default_rng(config["groups"]).multinomial(g,[1/g]*g,reps)
    w = draws[:,[order.index(i) for i in keep]]
    seeds = np.random.default_rng(config["seeds"]).multinomial(6,[1/6]*6,reps)
    count = 0
    def check(x, stored):
        nonlocal count
        arr = x[mask]
        assert arr.shape[0]==len(keep)
        np.testing.assert_allclose(arr.mean(), stored["mean"], atol=1.e-10,rtol=1.e-12)
        np.testing.assert_allclose(arr.mean(0), stored["per_seed"], atol=1.e-10,rtol=1.e-12)
        tmp = w@arr/w.sum(axis=1,keepdims=True)
        for name,z in (("groups",tmp.mean(-1)),("crossed",(seeds*tmp).sum(-1)/6)):
            np.testing.assert_allclose(np.percentile(z,[2.5,97.5]),stored[name], atol=1.e-10,rtol=1.e-12)
        count += 1
    for tag,table in truth["summary"].items():
        assert set(table)==set(rates[tag])
        for k,s in table.items():
            check(rates[tag][k]*100,s)
    for tag,table in truth["contrasts"].items():
        method,other = tag.split("-")
        for k,s in table.items():
            check((rates[method][k]-rates[other][k])*100,s)
    if errors:
        ours,stored = errors
        for name,table in stored.items():
            terms=name.split("-")
            for k,s in table.items():
                z=ours[terms[0]][k]
                if len(terms)>1:
                    z=z-ours[terms[1]][k]
                check(z,s)
    return count


def audit(rows, pairs, ab, truth):
    rates = {k:measures(rows,k,z) for k,z in ab.items()}
    def margin(x):
        return np.stack((x[...,0,0]-x[...,0,1], x[...,1,1]-x[...,1,0]),-1).astype(float)
    errors = {}
    for tag in truth["margin_error"]:
        if "-" in tag:
            continue
        u = margin(ab[tag])-margin(ab["native"])
        v = margin(ab["text" if tag=="text" else "swap_"+tag])-margin(ab["swap_native"])
        # Orthogonal projection onto the equality subspace and its complement.
        diff = (u*u + v*v - 2*u*v).mean((2,3))*.25
        total = (u*u + v*v).mean((2,3))*.5
        errors[tag] = dict(overall=total,difference=diff,common=total-diff)
    keys = [r["key"] for r in rows]
    ids = [min(k,pairs[k]) for k in keys]
    strict = np.array([not (r["fsd_author"] or r["older_author"]) for r in rows])
    intact = strict & strict[[keys.index(pairs[k]) for k in keys]]
    n=0
    for name,mask in (("full",np.ones(len(rows),bool)),("restricted",strict),("intact",intact)):
        n += check_subset(ids,mask,truth["bootstrap"],rates,truth["evaluation"][name],
                          (errors,truth["margin_error"]) if name=="full" else None)
    return n


def with_calibration(ab, biases):
    for tag,bias in biases.items():
        for key in ("","swap_"):
            z = ab[key+tag].astype(float)
            z[...,0,0] += bias
            z[...,1,1] += bias
            ab[key+"cal_"+tag] = z
    return ab


def main(folder):
    def data(name):
        return json.loads((folder/f"{name}.json").read_bytes())
    rows = data("sources")["recordings"]
    swaps = data("audio")["swaps"]["recordings"]
    lock = data("lock")
    result = data("results")
    assert result["lock"]==sha256((folder/"lock.json").read_bytes()).hexdigest()
    assert set(result["models"])=={"qwen","dasheng"} and len(rows)==100
    assert lock["seeds"]==[17,23,41,53,67,79] and len(swaps)==100
    assert lock["bootstrap"]==dict(n=20000,groups=2026121907,seeds=2026121908)
    for m,current in result["models"].items():
        assert current["bootstrap"]==lock["bootstrap"]
        for part in ("ingest","read"):
            assert sha256((folder/f"{m}-test-{part}.npz").read_bytes()).hexdigest()==current["provenance"][part]
        ab = {}
        with np.load(folder/f"{m}-test-ingest.npz") as z:
            for key in z.files:
                ab[key] = z[key] if key=="matched" else z[key][:,None]
        with np.load(folder/f"{m}-test-read.npz") as z:
            for tag in sorted({name.split("-")[0] for name in z.files}):
                if tag.endswith("quarter"):
                    ab[tag] = z[tag][:,None]
                else:
                    ab[tag]=np.stack([z[f"{tag}-{s}"] for s in lock["seeds"]], axis=1)
        n = audit(rows,swaps,with_calibration(ab, lock["models"][m]["calibration"]),current)
        assert n==1074
        print(m,n,"estimates and two sets of bounds matched the standalone calculation")


if __name__=="__main__":
    assert __debug__
    main(Path(__file__).resolve().parent/"evidence/natural")
