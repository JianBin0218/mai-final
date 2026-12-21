"""Fit four native inputs to whole-record and within-record contrasts.

No target questions, labels or other recordings enter the objective. Both the
teacher and the four-input fit use ordinary dense positions throughout.
"""
import math
import torch
import torch.nn.functional as F
from reader import run
from generate import ask_words
from trace_memory import begin,fixed,extract,scaled,time_weights

PROMPT='Which sound stands out most in this recording?'
MODES=('generic','generated')


def divide(v):
    assert v.ndim==2 and len(v)>=4
    n=len(v)//2
    return (v[:n],v[n:])


def observations(x,m,a,writer,mode):
    assert mode in MODES
    pre,common=fixed(x,writer)
    if mode=='generic':return pre,[common,common,common],[]
    words=ask_words(x,m,[(u,PROMPT) for u in divide(a)],chunk=2)
    stems=['Is there a sound like "'+(' '.join(w['text'].split()) or 'a sound')+'"?'
            for w in words]
    prompts=[s+run.SUFFIX[j] for s in stems for j in (0,1)]+stems
    pair=[x.template(q) for q in prompts]
    assert all(torch.equal(p,pre) for p,t in pair)
    texts=[t for p,t in pair]
    for i in (-1,-2):texts[i]=torch.cat((texts[i],writer['tokens'].to(a.dtype)))
    # At most three independent prompts at once.
    return pre,[common,[texts[0],texts[1],texts[4]],[texts[2],texts[3],texts[5]]],words


def forward(x,pre,tails,a,binary):
    """Suffix traces and two-option margins for one whole recording or one part."""
    h=extract(x,pre,tails,a)
    if not binary:return scaled(h),None
    last=torch.stack([h[:,-1,i,len(tails[i])-1] for i in range(2)],1)
    logits=F.linear(last.to(x.head.dtype),x.head).float()
    orientation=logits.new_tensor([1.,-1.])
    return scaled(h),torch.tanh(orientation*(logits[...,0]-logits[...,1])/4.)


def halves(x,pre,tails,z,binary):
    first,second=divide(z)
    if len(first)==len(second):
        return forward(x,pre,tails,torch.stack((first,second)),binary)
    a,b=forward(x,pre,tails,first[None],binary),forward(x,pre,tails,second[None],binary)
    return tuple(None if u is None else torch.cat([u,v]) for u,v in zip(a,b,strict=True))


def compare(got,ref,wt):
    """Same-state fit plus agreement of the change between two windows."""
    h,m=got
    target,a=ref
    e=(h-target).square().div(1.+.25*target.abs()).mean(-1)
    base=(e*wt).sum((-1,-2)).mean()
    diff=base.new_zeros(())
    soft=base.new_zeros(())
    if len(h)==2:
        gap=h-target
        change=(gap[0]-gap[1]).square()
        scale=1.+.125*target.abs().sum(0)
        diff=(change.div(scale).mean(-1)*wt).sum((-1,-2)).mean()
    if m is not None:
        e=m-a
        soft=e.square().mean()
        if len(e)==2:soft=soft+.5*(e[0]-e[1]).square().mean()
    return torch.stack((base,.5*diff,.03*soft))


def layout(mode,steps=72):
    assert mode in MODES and steps>=12 and (steps-8)%4==0
    return dict(start='window_'+mode,steps=steps,mode=mode,keep=sorted({0,8,4*((steps//2)//4),steps}),
                prompt=PROMPT,lr=.065,warm=8,decay=.12)


@torch.no_grad()
def fit(x,m,a,writer,settings):
    pre,tests,words=observations(x,m,a,writer,settings['mode'])
    plan=[]
    for idx,tails in enumerate(tests):
        binary=(idx>0 and settings["mode"]=="generated")
        wt=time_weights(tails)
        plan.append((False,tails,wt,binary,forward(x,pre,tails,a[None],binary)))
        plan.append((True,tails,wt,binary,halves(x,pre,tails,a,binary)))
    start=begin(a[None],'pool')[0].float()
    scale=start.square().mean().sqrt().clamp_min(1.e-6)
    direction=torch.zeros_like(start,requires_grad=True)
    opt=torch.optim.Adam([direction],lr=settings['lr'],betas=(.9,.98),eps=1.e-9)
    snapshots={}
    curve=[]
    steps=settings['steps']
    for i in range(steps+1):
        opt.zero_grad(set_to_none=True)
        # First eight updates use the plain trace objective.
        # Keep the common full-record objective at every recorded checkpoint.
        phase=0 if i<settings['warm'] else (i-settings['warm'])%4
        if phase>=2:phase+=2*(((i-settings["warm"])//4)%2)
        parts,tails,wt,binary,target=plan[phase]
        with torch.enable_grad():
            z=(start+scale*direction).to(x.dtype)
            if i in settings['keep']:
                assert phase==0
                snapshots[i]=z.detach().contiguous().clone()
            v=halves(x,pre,tails,z,binary) if parts else forward(x,pre,tails,z[None],binary)
            terms=compare(v,target,wt)
            curve.append(terms.detach())
            if i==steps:break
            terms.sum().backward()
        opt.param_groups[0]['lr']=settings['lr']*(settings['decay']+
                              (1-settings['decay'])*math.cos(.5*math.pi*i/steps)**2)
        opt.step()
    history=torch.stack(curve)
    assert torch.isfinite(history).all()
    return snapshots,history,words
