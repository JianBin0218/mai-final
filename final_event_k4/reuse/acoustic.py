"""Question-free acoustic records. All per-example information occupies exactly 8D bytes."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from worker import K,A

def state(model,device,legacy=False):
    if legacy:
        p=K/'split_store'/model/'basis.pt'
        return torch.load(p,map_location=device,weights_only=True)
    with np.load(A/model/'frame_pca.npz',allow_pickle=False) as bank:
        return {k:torch.from_numpy(a).to(device) for k,a in bank.items()}


def config(width,mode,length):
    if mode=='legacy':
        return 64, (4*width-1)//64,16
    b={'bf':16,'q8':8,'q4':4}[mode.split('_')[0]]
    n=length if '_' not in mode else int(mode.split('_')[1])
    rank=min(1056, 64*width//(n*b))
    return n,rank,b


def temporal(a,n):
    if len(a)==n:
        return a.float()
    return F.adaptive_avg_pool1d(a.float().T[None],n)[0].T.contiguous()


def quantize(v,b,scale):
    if b==16:
        return v.contiguous().bfloat16().view(torch.uint8).flatten()
    w=v/scale.clamp_min(1.e-9)
    if b==8:
        return w.mul(26.).round().clamp_(-127,127).to(torch.int8).view(torch.uint8).flatten()
    # Signed square-root companding. The inverse has an exact zero.
    val=(w.abs().sqrt()*3.4).round().clamp_(0,7)*w.sign()+7
    q=val.flatten().byte()
    if len(q)%2:q=torch.cat([q,q.new_zeros(1)])
    return q[::2]+(q[1::2]<<4)


def inverse(data,n,r,b,scale):
    if b==16:
        return data[:2*n*r].view(torch.bfloat16).float().view(n,r)
    if b==8:
        return data[:n*r].view(torch.int8).float().view(n,r)/26.*scale
    v=data[:(n*r+1)//2]
    w=torch.stack((v&15,v>>4),1).flatten()[:n*r].float().view(n,r)-7
    return w.sign()*(w/3.4).square()*scale


def encode(a,mode,bank):
    width=a.size(1)
    out=torch.zeros(8*width,device=a.device,dtype=torch.uint8)
    if mode=='pool4':
        return temporal(a,4).bfloat16().contiguous().view(torch.uint8).flatten()
    n,r,b=config(width,mode,len(a))
    values=(temporal(a,n)-bank['center'])@bank['basis'][:,:r]
    raw=quantize(values,b,bank['rms'][:r] if b!=16 else None)
    offset=2 if mode=='legacy' else 0
    out[offset:offset+len(raw)]=raw
    return out


def decode(data,mode,bank,length):
    assert data.ndim==1 and data.dtype==torch.uint8
    width=len(data)//8
    if mode=='pool4':
        return data.view(torch.bfloat16).view(4,width)
    n,r,b=config(width,mode,length)
    values=inverse(data[2 if mode=='legacy' else 0:],n,r,b,bank['rms'][:r] if b!=16 else None)
    a=values@bank['basis'][:,:r].T+bank['center']
    if mode!='legacy' and n!=length:
        a=F.interpolate(a.T[None],size=length,mode='linear',align_corners=False)[0].T
    return a.contiguous().bfloat16()


def check(a,mode,bank):
    v=encode(a,mode,bank)
    assert v.numel()==a.size(1)*8
    b=decode(v,mode,bank,len(a))
    assert b.isfinite().all() and b.dtype==a.dtype
    return b
