"""Fit four native BF16 inputs by transferring changes in the specialized writer's response."""
import math
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from reader import run
from trace_memory import scaled,extract,begin,fixed,time_weights,loss
from response_probes import QUESTIONS,batches


def observe(x,a,param,qs):
    """Full forward with right padding. Keep the gradient through the two model passes."""
    pre=x.template(None)[0]
    query=[torch.cat((x.template(q)[1],param['tokens'].to(x.dtype))) for q in qs]
    h=extract(x,pre,query,a[None])[0]
    # Depths x questions x four writer states x model width.
    z=torch.stack([h[:,i,len(t)-4:len(t)] for i,t in enumerate(query)],1)
    states=z[-1].float()*param['scale']+param['bias']
    seq=[]
    for v,q in zip(states,qs,strict=True):
        for order in (0,1):
            prefix,tail=x.template(q+run.SUFFIX[order])
            seq.append(torch.cat((prefix,v.to(x.dtype),tail)))
    hid=x.m.lm.model(inputs_embeds=pad_sequence(seq,batch_first=True),use_cache=False).last_hidden_state
    final=torch.stack([hid[i,len(s)-1] for i,s in enumerate(seq)])
    logits=F.linear(final,x.head).float().reshape(len(qs),2,2)
    margin=(logits[...,0]-logits[...,1])*logits.new_tensor([1.,-1.])
    return scaled(z).transpose(0,1),margin


def transfer(s,t,temp,change,weight):
    z,v=s
    teacher,ref=t
    gap=(z-teacher)*torch.rsqrt(1.+.25*teacher.abs())
    delta=gap-gap.mean(0,keepdim=True)
    a,b=v/temp,ref/temp
    # KL(Ber(sigmoid(b)) || Ber(sigmoid(a))) from natural parameters.
    kl=F.softplus(a)-F.softplus(b)-(a-b)*torch.sigmoid(b)
    return torch.stack((gap.square().mean(),change*delta.square().mean(),weight*kl.mean()))


def optimizer(z,rate):
    d=z.float().square().mean().sqrt().clamp_min(1.e-6)
    noise=torch.zeros_like(z,dtype=torch.float32,requires_grad=True)
    opt=torch.optim.Adam([noise],lr=rate,betas=(.9,.98),eps=1.e-9)
    return opt,noise,d


def update(opt,obj,step,total,start,end):
    opt.zero_grad(set_to_none=True)
    obj.backward()
    opt.param_groups[0]['lr']=start*(end+(1.-end)*math.cos(.5*math.pi*step/total)**2)
    opt.step()


@torch.no_grad()
def warm(x,a,param,steps):
    pre,tails=fixed(x,param)
    weight=time_weights(tails)
    ref=scaled(extract(x,pre,tails,a[None]))
    z=begin(a[None],'pool').float()
    opt,noise,d=optimizer(z,.065)
    for i in range(steps):
        with torch.enable_grad():
            obj=loss(extract(x,pre,tails,z+noise*d),ref,weight).sum()
            update(opt,obj,i,40,.065,.15)
    return (z+d*noise)[0].to(x.dtype).clone()


@torch.no_grad()
def fit(x,a,param,settings):
    assert a.ndim==2 and a.dtype==x.dtype and a.size(0)>4
    assert all(not p.requires_grad for p in x.m.lm.parameters())
    assert all(not param[k].requires_grad for k in ('tokens','scale','bias'))
    initial=warm(x,a,param,settings['warm']).float()
    def all_probes(y):
        parts=[observe(x,y,param,QUESTIONS[j:j+4]) for j in range(0,len(QUESTIONS),4)]
        return tuple(torch.cat(v,0) for v in zip(*parts,strict=True))
    ref=all_probes(a)
    def parts(student,teacher):
        return transfer(student,teacher,settings['temperature'],settings['change'],settings['weight'])
    opt,noise,d=optimizer(initial,settings['rate'])
    answers={}
    reports={}
    curve=[]
    steps=settings['steps']
    order=list(batches(ref[1].mean(1).tolist(),steps,settings['seed']))
    assert len(order)==steps
    for i in range(steps+1):
        if i in settings['keep']:
            v=(initial+d*noise).to(x.dtype).contiguous().clone()
            y=all_probes(v)
            answers[i]=v
            reports[str(i)]=dict(parts=parts(y,ref).tolist(),margin=y[1].tolist())
        if i==steps:break
        ids=list(order[i])
        teacher=(ref[0][ids],ref[1][ids])
        with torch.enable_grad():
            v=(initial+d*noise).to(x.dtype)
            student=observe(x,v,param,[QUESTIONS[j] for j in ids])
            values=parts(student,teacher)
            curve.append(values.detach())
            update(opt,values.sum(),i,steps,settings['rate'],.12)
    progress=torch.stack(curve)
    assert progress.isfinite().all() and all(t.isfinite().all() for t in answers.values())
    return answers,dict(teacher=ref[1].tolist(),summary=reports,steps=progress.tolist())
