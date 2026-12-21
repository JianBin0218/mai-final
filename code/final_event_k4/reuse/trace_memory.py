"""Per-record fitting of four BF16 inputs with three fixed prompts.

An exploratory baseline. There is no access to actual questions, class names,
initial writes, labels or scored examples in the optimization. The only trainable
tensor is that one recording's four inputs to the frozen native decoder.
"""
import math
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from reader import run
from acoustic import temporal


def fixed(x,param):
    texts=['Describe the different sounds in this recording.',
           'Can you hear any sound?'+run.SUFFIX[0],
           'Can you hear anything?']
    pre=x.template(None)[0]
    assert all(torch.equal(pre,x.template(t)[0]) for t in texts)
    tails=[x.template(t)[1] for t in texts]
    tails[-1]=torch.cat([tails[-1],param['tokens'].to(x.dtype)])
    return pre,tails


def layer_ids(n):
    return sorted(set(max(1,round(n*k/8)) for k in range(2,9)))


def extract(x,prefix,suffixes,features):
    # Each forward pass has independent causal sequences with right padding.
    b=features.size(0)
    m=len(suffixes)
    width=features.size(2)
    base=torch.cat((prefix.expand(b,-1,-1),features.to(x.dtype)),1)
    query=pad_sequence(suffixes,batch_first=True)
    states=torch.cat([base[:,None].expand(-1,m,-1,-1),query[None].expand(b,-1,-1,-1)],2)
    layer=x.m.lm.model(inputs_embeds=states.flatten(0,1).contiguous(),
                       use_cache=False,output_hidden_states=True).hidden_states
    ids=layer_ids(len(layer)-1)
    n=len(prefix)+features.size(1)
    # Compare only suffix states. No score from either model is part of the loss.
    h=torch.stack([layer[i][:,n:,:] for i in ids]).view(len(ids),b,m,-1,width)
    return h.permute(1,0,2,3,4)


def time_weights(tails):
    p=max(map(len,tails))
    # Each prompt has equal mass. Give half of it to the final positions.
    wt=torch.zeros(len(tails),p,device=tails[0].device)
    for j,t in enumerate(tails):
        end=len(t)
        m=min(end,4 if j==len(tails)-1 else 1)
        wt[j,:end]=.5/end
        wt[j,end-m:end]+=.5/m
    return wt/wt.sum()


def scaled(h):
    return F.normalize(h.float(),dim=-1,eps=1.e-6)*math.sqrt(h.size(-1))


def loss(h,ref,wt):
    # Temper extremely large residual-stream features without comparing only
    # the small ones. Average separately within a clip to avoid cross-clip fits.
    gap=scaled(h)-ref
    err=gap.square().div(1.+.25*ref.abs()).mean(-1)
    return (err*wt).sum((-1,-2)).mean(-1)


def begin(audio,which):
    if which=='pool':
        return torch.stack([temporal(a,4) for a in audio])
    if which=='distinct':
        # A real frame far from the temporal center of the cloud in each window.
        out=[]
        for a in audio.float():
            z=[]
            center=a.mean(0)
            for v in a.tensor_split(4,dim=0):
                strength=(v-center).square().sum(-1)
                z.append(v[strength.argmax()])
            out.append(torch.stack(z))
        return torch.stack(out)
    raise ValueError(which)


@torch.no_grad()
def fit(x,audio,param,settings):
    assert audio.ndim==3 and audio.size(1)>=4 and audio.dtype==x.dtype
    start=settings['start']
    steps=settings['steps']
    lr=settings['lr']
    prefix,tails=fixed(x,param)
    wt=time_weights(tails)
    target=scaled(extract(x,prefix,tails,audio))
    z0=begin(audio,start).float()
    dev=z0.square().mean((1,2),keepdim=True).sqrt().clamp_min(1.e-6)
    normal=torch.zeros_like(z0,requires_grad=True)
    opt=torch.optim.Adam([normal],lr=lr,betas=(.9,.98),eps=1.e-9)
    history=[]
    snapshots={}
    for i in range(steps+1):
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            new=z0+normal*dev
            objective=loss(extract(x,prefix,tails,new),target,wt)
            if i in settings['keep']:
                record=new.detach().to(x.dtype).contiguous()
                snapshots[i]=record
                assert record.shape==(len(audio),4,audio.size(-1))
            history.append(objective.detach())
            if i==steps:break
            objective.sum().backward()
        opt.param_groups[0]['lr']=lr*(.15+.85*math.cos(.5*math.pi*i/steps)**2)
        opt.step()
    curve=torch.stack(history,1)
    assert torch.isfinite(curve).all()
    return snapshots,curve
