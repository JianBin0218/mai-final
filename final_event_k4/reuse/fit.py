"""Fit a frame PCA transform on writer-training ESC features, without any questions or answers."""
import sys, os
from pathlib import Path
import numpy as np
import torch
from worker import A,C,K,D
from sources import save, read, sha

def fit(model):
    folder=C/'features'/model/'train'
    index=read(folder/'complete.json')['records']
    assert len(index)==192
    examples=read(D/'training.json')
    samples=[]
    for i,c in enumerate(examples):
        r=index[str(i)]
        p=folder/f'{i}.pt'
        assert r['path']==c['path'] and r['wave']==sha(Path(c['path'])) and sha(p)==r['sha256']
        x=torch.load(p,map_location='cpu',weights_only=True)
        assert x.dtype==torch.bfloat16 and len(x)>=32
        rows=(2*np.arange(32)+1)*len(x)//64
        samples.append(x[rows].float().numpy())
    X=np.concatenate(samples)
    print(model,X.shape,'forming training covariance',flush=True)
    center=X.mean(axis=0)
    X-=center
    cov=(X.T@X)/len(X)
    values,V=np.linalg.eigh(cov)
    r=min(1056,X.shape[1])
    var=values[::-1][:r].copy()
    basis=V[:,::-1][:,:r].copy()
    assert np.isfinite(basis).all() and var[0]>var[-1]
    root=A/model
    root.mkdir(exist_ok=True)
    dest=root/'frame_pca.npz'
    tmp=dest.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez(f,center=center,basis=basis,rms=np.maximum(var,1e-12)**.5)
    if dest.exists():
        with np.load(dest) as q:
            assert np.array_equal(q['center'],center) and np.array_equal(q['basis'],basis)
        tmp.unlink()
    else:
        tmp.replace(dest)
    report=dict(model=model,feature_index=sha(folder/'complete.json'),training=sha(D/'training.json'),
        samples=len(X),width=len(center),rank=r,sha=sha(dest),bytes=dest.stat().st_size,
        coverage={str(i):float(np.sum(var[:i])/np.trace(cov)) for i in [16,32,64,128,256,512,1024]})
    print(report,flush=True)
    save(root/'frame_pca.json',report)

if __name__=='__main__':
    assert os.sched_getaffinity(0)<=set(range(4)) and not torch.cuda.is_available()
    for m in sys.argv[1:]:
        fit(m)
