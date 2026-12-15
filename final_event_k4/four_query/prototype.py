"""A closed-vocabulary control using only training centroids and the four-bit record.

This is a binary classifier with known temporal slots. It never calls the native decoder.
"""
import json
import numpy as np
from pathlib import Path
from paired import BUILD, K, summary
from sources import read, save, sha
from measures import BITS, CHANGE_W, W

D = K/"coupling"


def l2(v):
    return v/np.maximum(1.e-8,np.linalg.norm(v,axis=-1,keepdims=True))


def normalized_halves(packets):
    """Whiten by the frame transform's RMS. Its multiplication cancels the inverse scaling."""
    assert packets.dtype==np.uint8 and packets.ndim==2
    n = int(packets[0,-2]) + 256*int(packets[0,-1])
    assert np.all(packets[:,-2:].astype(int) @ [1,256] == n)
    r = min(1056, 2*packets.shape[1]//n)
    out = []
    for start in range(0,len(packets),16):
        block = packets[start:start+16].copy()
        block[:,-2:] = 119
        raw = np.stack((block & 15,block >> 4),-1).reshape(len(block),-1)[:,:n*r]
        v = raw.reshape(len(block),n,r).astype(np.float64) - 7.
        z = v*np.abs(v)/3.4**2
        out.append(np.stack([z[:,:n//2].mean(1),z[:,-(n//2):].mean(1)],axis=1))
    return np.concatenate(out)


def training(model):
    rows = read(D/"training.json")
    vocab = sorted({q["stem"] for row in rows for q in row["questions"]})
    ids = np.array([[vocab.index(q["stem"]) for q in row["questions"]] for row in rows])
    y = np.array([[i for i,q in zip(idx,row["questions"]) if q["yes"]] for idx,row in zip(ids,rows)])
    path = BUILD/model/"train.npy"
    assert sha(path)==read(BUILD/model/"packets.json")["train"]["sha256"]
    features = normalized_halves(np.load(path,allow_pickle=False))
    return features, ids, y, vocab


def fit(features, labels):
    center = features.mean(0)
    x = l2(features-center)
    classes = np.arange(49)
    assert np.isin(labels,classes).all()
    # The labels identify positive sources during training. Match to either half at test time.
    table = l2(np.stack([x[labels==c].sum(0) for c in classes]))
    return center,table


def similarity(features,ids,center,table):
    raw = (l2(features-center)@table.T).max(axis=1)
    return np.take_along_axis(raw,ids,axis=1)


def threshold(model):
    z,ids,labels,vocab = training(model)
    scores = np.empty(ids.shape)
    assert np.array_equal(np.unique(labels), np.arange(49))
    group = np.arange(len(z))//4
    for i in range(48):
        mask = group!=i
        scores[~mask] = similarity(z[~mask],ids[~mask],*fit(z[mask],labels[mask]))
    return fitted_cutoff(scores)


def fitted_cutoff(scores):
    # A missing class in a validation fold has an all-zero prototype. Its paired score is zero at every cutoff.
    v = np.unique(scores)
    cut = (v[1:]+v[:-1])/2
    ok = (scores.reshape(1,-1,4,4) > cut[:,None,None,None]) == BITS[None,None]
    counts = (ok & ok[:,:,CHANGE_W,W]).sum(axis=(1,2,3))
    best = cut[counts==counts.max()]
    return float(best[len(best)//2])


def classifier(model,expanded=False):
    z,ids,labels,vocab = training(model)
    if not expanded:
        return vocab, fit(z,labels), threshold(model)
    # Distinct parents throughout the support and calibration sets. No dev label sets a threshold.
    folder = BUILD/model
    file = folder/"extra.npy"
    provenance = read(folder/"extra.json")
    assert sha(file) == provenance["packets"]
    design = read(BUILD/"expanded/waves.json")
    idx = np.array([v["index"] for v in design])
    assert np.array_equal(idx,np.tile(np.arange(len(z)),6))
    x = normalized_halves(np.load(file, allow_pickle=False))
    params = fit(x,labels[idx])
    cut = fitted_cutoff(similarity(z,ids,*params))
    return vocab, params, cut


def predict(model,raw,stems,expanded=False):
    vocab,params,cut = classifier(model,expanded)
    wanted = np.array([[vocab.index(t) for t in qs] for qs in stems])
    scores = similarity(normalized_halves(raw),wanted,*params)
    # The classifier has no option order. Duplicate the same decision for compatibility only.
    bit = (scores > cut).astype(np.int8)
    logits = np.stack((np.stack([bit,1-bit],-1),np.stack([1-bit,bit],-1)),-2)
    return scores,logits,cut


def report(model,raw,stems,expanded=False):
    scores,logits,cut = predict(model,raw,stems,expanded)
    rate = summary(logits)
    val = scores.reshape(-1,4,4)
    d = (val-val[:,CHANGE_W,W]) * (2*BITS.astype(int)-1)
    return dict(cutoff=cut,rank=float((d>0).mean()),ties=float((d==0).mean()),scores=scores.tolist(),
                single=float(rate["redirect"].mean()),paired=float(rate["redirect_pair"].mean()))


if __name__ == "__main__":
    import sys
    expanded = "--extra" in sys.argv
    data = {}
    stems = [c["stems"] for g in read(D/"mixtures.json")["FSD"][:32] for c in g["clips"][::2]]
    for m in ("qwen","dasheng"):
        raw = np.load(BUILD/m/"dev.npy",allow_pickle=False)
        data[m] = report(m,raw,stems,expanded)
        print(m,{k:v for k,v in data[m].items() if k!="scores"})
    save(BUILD/("prototype_extra.json" if expanded else "prototype.json"),data)
