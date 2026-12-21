"""A fixed-size frame transform with an in-band length. The decoder needs no earlier question."""
import torch
from acoustic import encode,decode,config

def write_record(a,bank,mode='q4'):
    assert a.ndim==2 and 1<=len(a)<=65535 and a.size(1)==len(bank['center'])
    assert mode in ('bf','q8','q4')
    t=len(a)
    n,r,b=config(a.size(1),mode,t)
    if r==0:raise ValueError('recording too long for current format')
    v=encode(a,mode,bank)
    assert v.ndim==1 and v.numel()==8*a.size(1) and v.dtype==torch.uint8
    v[-2]=t%256
    v[-1]=t//256
    return v


def unpack(v,bank,mode='q4'):
    assert mode in ('bf','q8','q4')
    assert v.dtype==torch.uint8 and v.shape==(8*len(bank['center']),)
    lo,hi=v[-2:].tolist()
    t=lo+256*hi
    if not t or config(len(bank['center']),mode,t)[1]==0:
        raise ValueError('invalid record length')
    raw=v.clone()
    raw[-2:]=119 if mode=='q4' else 0
    return decode(raw,mode,bank,t)
