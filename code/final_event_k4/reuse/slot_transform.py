"""Create four-slot, layerwise projected keys and values from one acoustic sequence."""
import numpy as np
import torch
from reader import prefix
from slots import shrink,spans,fixed_probes,catkv,shared_prefix,ask
from slot_codec import encode,decode

VARIANTS=('unit4','mass4','outer4','val4','fit4','edge4')


def define(t,method):
    assert method in VARIANTS
    edges=spans(t,4,protect=method in ('edge4','outer4'))
    counts=np.diff(edges).tolist() if method!='unit4' else None
    return edges,counts


def write(x,a,param,method):
    kv=prefix(x,a)
    edges,_=define(len(a),method)
    q=fixed_probes(x,kv,param) if method in ('val4','fit4','edge4') else None
    return shrink(kv,len(a),edges,q,rk=None if method=='val4' else .5)


def create(x,a,param,method,bank,bits):
    z=write(x,a,param,method)
    return encode(z,len(a),a.size(1),bank,bits)


def readback(x,cache,raw,stems,weights,method,bank,bits):
    z,t=decode(raw,x.m.embed.embedding_dim,bank,bits)
    _,counts=define(t,method)
    kv=catkv(cache,z)
    assert kv[0][0].size(2)==cache[0][0].size(2)+4
    return ask(x,kv,stems,weights,cache[0][0].size(2)+t,counts)
