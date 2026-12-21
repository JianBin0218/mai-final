"""Read compressed coefficients without restoring a whole hidden-width sequence."""
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
from acoustic import config,inverse
from positions import plan,average,geometry,uniform,STRATEGIES
from reader import current,prompts


def unpack_coefficients(packet,bank):
    assert packet.ndim==1 and packet.dtype==torch.uint8
    d=len(bank['center'])
    assert packet.numel()==8*d
    lo,hi=packet[-2:].tolist()
    t=lo+256*hi
    assert 0<t<=65535
    n,r,b=config(d,'q4',t)
    assert n==t and r>0
    v=packet.clone()
    v[-2:]=119
    return inverse(v,t,r,b,bank['rms'][:r]).cpu().numpy()


def summarize(z,bank,requests):
    # The only shared input is a list of allowed lengths. Any requested
    # subset of lengths gives exactly the same means as decoding all at once.
    parsed=[(k,*k.rsplit('_',1)) for k in requests]
    targets=sorted({int(n) for _,mode,n in parsed if mode.startswith('optimal')})
    optimal=plan(z,targets) if targets else {}
    t,r=z.shape
    representations={}
    for key,mode,n in parsed:
        n=int(n)
        assert mode in STRATEGIES and 0<n<=t
        k=(mode.startswith('optimal'),n)
        if k not in representations:
            edges=optimal[n] if k[0] else uniform(t,n)
            means=torch.from_numpy(average(z,edges)).to(bank['basis'].device)
            reps=(means@bank['basis'][:,:r].T+bank['center']).contiguous().bfloat16()
            assert reps.shape==(n,len(bank['center']))
            representations[k]=(reps,edges)
        reps,edges=representations[k]
        yield key,reps,edges,mode.endswith('_time')


def hidden(x,pre,inputs,tails,edges,timed):
    assert len(edges)==len(inputs)+1
    seq=pad_sequence([torch.cat((pre,inputs.to(x.dtype),v)) for v in tails],batch_first=True)
    options={}
    if timed:
        ids,causal=geometry(len(pre),edges,max(map(len,tails)))
        assert len(ids)==seq.size(1)
        idx=torch.from_numpy(ids).to(seq.device)
        mask=torch.from_numpy(causal).to(device=seq.device,dtype=seq.dtype)
        options=dict(position_ids=idx[None].expand(len(tails),-1),
                     attention_mask=mask[None,None].expand(len(tails),1,-1,-1))
    y=x.m.lm.model(inputs_embeds=seq,use_cache=False,**options).last_hidden_state
    return y[:,len(pre)+len(inputs):]


def direct_read(x,a,tails,edges,timed):
    pre=x.template(None)[0]
    h=hidden(x,pre,a,tails,edges,timed)
    last=torch.stack([h[j,len(v)-1] for j,v in enumerate(tails)])
    return F.linear(last,x.head).float()


def rewrite(x,a,stems,weights,edges,timed):
    pre=x.template(None)[0]
    suffix=[torch.cat((x.template(q)[1],w['tokens'].to(x.dtype))) for w in weights for q in stems]
    h=hidden(x,pre,a,suffix,edges,timed)
    states=torch.stack([h[j,len(v)-4:len(v)] for j,v in enumerate(suffix)])
    states=states.reshape(len(weights),len(stems),4,-1).float()
    scale=torch.stack([w['scale'] for w in weights])[:,None,None]
    bias=torch.stack([w['bias'] for w in weights])[:,None,None]
    return states*scale+bias


def read(x,a,stems,weights,edges,timed,method):
    assert method in ('direct','rebind') and len(stems)
    if method=='direct':
        seq=[x.template(t)[1] for t in prompts(stems)]
        return direct_read(x,a,seq,edges,timed).view(1,len(stems),2,2)
    # Cap the memory footprint of the longest six-seed batches.
    limit=3 if len(a)>=96 else 6
    z=torch.cat([rewrite(x,a,stems,weights[i:i+limit],edges,timed)
                 for i in range(0,len(weights),limit)])
    return current(x,z,stems)
