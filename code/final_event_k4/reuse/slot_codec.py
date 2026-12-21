"""Optional physical four-position prefix format.

One shared per-layer transform per key or value, pooled across four positions.
Like the frame code, the original length replaces the last four coefficients.
"""
from pathlib import Path
import numpy as np
import torch
from acoustic import quantize,inverse

N=4
D=128


def rank(width,depth,bits):
    assert bits in (4,8)
    r=8*width*8//(2*depth*N*bits)
    assert r>0 and r*2*depth*N*bits==64*width
    return r


def fit_rows(x,r):
    # x: [training recording, window, head*head_dim]
    assert x.dtype==np.float32 and x.ndim==3 and x.shape[1]==N
    center=x.mean(0,dtype=np.float64).astype(np.float32)
    residual=(x-center).reshape(-1,x.shape[-1])
    # Equalize channels to avoid allocating the whole bitstream to high-scale heads.
    scale=np.sqrt(np.mean(np.square(residual),axis=0,dtype=np.float64)).astype(np.float32)
    scale=np.maximum(scale,max(.05*np.median(scale),1.e-6))
    a=residual/scale
    assert r<=min(a.shape)
    gram=a@a.T/len(a)
    eigen,vec=np.linalg.eigh(gram)
    energy=eigen[::-1][:r].copy()
    col=vec[:,::-1][:,:r]
    ok=energy>max(1.e-6,float(energy[0])*2.e-6)
    rms=np.sqrt(np.maximum(energy,1.e-12))
    basis=(a.T@col)/(np.sqrt(float(len(a)))*rms)
    basis[:,~ok]=0.
    rms[~ok]=1.
    return dict(center=center,scale=scale,basis=np.ascontiguousarray(basis,np.float32),rms=rms),dict(
            rank=int(ok.sum()),coverage=float(energy[ok].sum()/max(np.trace(gram),1.e-12)))


def flatten(s):
    # [layer, key/value, head, 4, 128] -> [layer*2, 4, channels]
    assert s.ndim==5 and s.size(1)==2 and s.size(3)==N and s.size(-1)==D
    return s.transpose(-3,-2).flatten(-2).flatten(0,1)


def transform(record,bank):
    a=flatten(record).float()
    assert a.shape==bank['center'].shape
    return torch.bmm((a-bank['center'])/bank['scale'][:,None,:],bank['basis'])


def encode(record,t,width,bank,bits=4):
    assert 0<t<65536
    r=rank(width,len(record),bits)
    z=transform(record,bank)[:,:,:r].contiguous()
    raw=quantize(z,bits,bank['rms'][:,None,:r])
    assert raw.ndim==1 and len(raw)==8*width
    raw[-2]=t%256
    raw[-1]=t//256
    return raw


def decode(raw,width,bank,bits=4):
    assert raw.ndim==1 and len(raw)==8*width and raw.dtype==torch.uint8
    lo,hi=raw[-2:].tolist()
    t=lo+256*hi
    assert t>=N
    b,n,d=bank['center'].shape
    assert n==N and b%2==0 and d%D==0
    r=rank(width,b//2,bits)
    clean=raw.clone()
    clean[-2:]=119 if bits==4 else 0
    coeff=inverse(clean,b*N,r,bits,1.).view(b,N,r)
    z=torch.bmm(coeff*bank['rms'][:,None,:r],bank['basis'][:,:,:r].transpose(1,2))
    a=z*bank['scale'][:,None,:]+bank['center']
    slots=a.view(b//2,2,N,d//D,D).transpose(2,3).contiguous()
    return slots,t


def to_bank(rows,device):
    return {key:torch.from_numpy(np.stack([r[key] for r in rows])).float().to(device) for key in rows[0]}


def read_bank(file,device):
    with np.load(file,allow_pickle=False) as f:
        return {key:torch.from_numpy(a).float().to(device) for key,a in f.items()}
