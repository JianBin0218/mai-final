"""Smaller four-bit archives. Discard lower-variance components in each frame.

Given the full-rate quantized numbers the lower-rate encoder can be evaluated
without touching the source recording. No question enters either stage.
"""
from worker import A,K,C
from design import sha,read,groups,locked,MODELS
from sources import save
from pathlib import Path
import os,sys
import numpy as np

DIVISORS=(2,4,8)

def capacity(width,f):
    assert f in DIVISORS and 8*width%f==0
    return 8*width//f

def path(m,key):
    return C/'rates'/m/(key+'.npz')

def parameters(data,width,f):
    b=capacity(width,f)
    assert len(data)==b
    t=int(data[-2])+256*int(data[-1])
    assert 0<t<=2*b
    r=min(1056,2*b//t)
    return t,r


def shrink(raw,width,f):
    assert raw.ndim==1 and raw.dtype==np.uint8 and len(raw)==8*width
    n=capacity(width,f)
    t=int(raw[-2])+256*int(raw[-1])
    lo=min(1056,2*n//t)
    hi=min(1056,16*width//t)
    # If the length field replaces any full-rate coefficients, only entries
    # strictly outside the smaller prefix may be missing.
    assert 0<lo<hi and hi-lo>=4
    digits=np.stack((raw&15,raw>>4),axis=1).reshape(-1)[:t*hi].reshape(t,hi)
    coeff=digits[:,:lo].flatten()
    assert coeff.max()<=14
    pack=np.zeros(2*n,dtype=np.uint8)
    pack[:t*lo]=coeff
    out=pack[::2]+16*pack[1::2]
    out[-2:]=raw[-2:]
    assert parameters(out,width,f)==(t,lo)
    return out


def unpack(data,bank,f):
    import torch
    from acoustic import inverse
    assert data.ndim==1 and data.dtype==torch.uint8
    n=len(bank['center'])
    assert len(data)==capacity(n,f)
    a,b=data[-2:].tolist()
    t=a+256*b
    assert 0<t<=2*len(data)
    r=min(1056,2*len(data)//t)
    raw=data.clone()
    raw[-2:]=119
    v=inverse(raw,t,r,4,bank['rms'][:r])
    return (v@bank['basis'][:,:r].T+bank['center']).contiguous().bfloat16()


def create(model):
    stamp=locked()
    frozen=read(A/model/'encode/complete.json')
    assert frozen['lock']==stamp
    width=read(A/model/'frame_pca.json')['width']
    folder=C/'rates'/model
    folder.mkdir(parents=True,exist_ok=True)
    meta={}
    for key,clips in groups():
        if clips[0]['tag']!='familiar':continue
        src=C/'records'/model/(key+'.npz')
        assert sha(src)==frozen['records'][src.name]
        with np.load(src,allow_pickle=False) as f:
            q=f['q4'][::2]
        arrays={'div'+str(j):np.stack([shrink(d,width,j) for d in q]) for j in DIVISORS}
        dest=path(model,key)
        if dest.exists():
            with np.load(dest,allow_pickle=False) as f:
                assert all(np.array_equal(f[k],arr) for k,arr in arrays.items())
        else:
            with dest.with_suffix('.part').open('wb') as f:np.savez(f,**arrays)
            dest.with_suffix('.part').replace(dest)
        meta[key]=sha(dest)
    assert len(meta)==80
    save(A/model/'rates.json',dict(lock=stamp,model=model,files=meta,constructor=sha(A/'rates.py')))
    print('Rate records for',model,len(meta),flush=True)
if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for m in sys.argv[1:] or MODELS:create(m)
