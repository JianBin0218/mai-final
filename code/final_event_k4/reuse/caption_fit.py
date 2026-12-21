"""Development experiment. Match the teacher's distributions over sound descriptions.

Only four input embeddings are fitted. The three generic probes are fixed, with
no event names, hypotheses provided by a user, labels or evaluated responses.
"""
import math
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from generate import ask_words
from open_design import INSTRUCTION
from positions import geometry,uniform
from reader import run

PROMPTS=(
    'What is making the sound near the beginning of this recording?',
    'What sound is heard at the end of this clip?',
    'Which sound best describes the entire audio recording?'
)
TEMP=1.6


@torch.no_grad()
def observations(x,m,a,writer):
    words=ask_words(x,m,[(a,q) for q in PROMPTS],chunk=3)
    left,tails=[],[]
    for prompt,out in zip(PROMPTS,words,strict=True):
        pre,suffix=x.template(prompt+INSTRUCTION)
        # Predict the first word and every subsequent piece up to the stop token.
        token=torch.tensor(out['ids'],dtype=torch.long,device=a.device)
        left.append(pre)
        tails.append(torch.cat([suffix,x.m.embed(token[:-1])]))
    for prompt in ('Can you hear any sound?'+run.SUFFIX[0],'Can you hear anything?'):
        pre,suffix=x.template(prompt)
        left.append(pre)
        tails.append(suffix)
    tails[-1]=torch.cat([tails[-1],writer['tokens'].to(a.dtype)])
    assert all(torch.equal(left[0],p) for p in left)
    return left[0],tails,words


def signals(x,obs,features,edges=None):
    pre,tails,words=obs
    b=len(tails)
    lead=torch.cat((pre,features.to(pre.dtype)))
    values=torch.cat((lead[None].expand(b,-1,-1),pad_sequence(tails,batch_first=True)),dim=1)
    options={}
    if edges is not None:
        assert len(features)==4 and len(edges)==5
        ids,mask=geometry(len(pre),edges,max(map(len,tails)))
        pos=torch.as_tensor(ids,device=values.device)
        bias=torch.as_tensor(mask,device=values.device,dtype=values.dtype)
        options=dict(position_ids=pos[None].expand(b,-1),
                     attention_mask=bias[None,None].expand(b,1,-1,-1))
    raw=x.m.lm.model(inputs_embeds=values,use_cache=False,output_hidden_states=True,**options)
    # Align only the readout positions. The answer token being predicted cannot
    # affect its own distribution under the causal mask.
    sizes=[len(v['ids']) for v in words]+[1,4]
    def selected(layer):
        return torch.cat([layer[i,len(lead)+len(t)-n:len(lead)+len(t)]
                          for i,(n,t) in enumerate(zip(sizes,tails,strict=True))])
    last=selected(raw.last_hidden_state)
    logits=x.m.lm.lm_head(last[:-5]).float()/TEMP
    n=len(raw.hidden_states)-1
    hidden=torch.stack([selected(raw.hidden_states[max(1,round(n*j/8))]) for j in range(3,9)])
    return logits,F.normalize(hidden.float(),dim=2)


def loss(scores,truth,wt,aux):
    logits,h=scores
    q,ref=truth
    # KL on the full vocabulary, averaged with equal weight per caption probe.
    kl=F.kl_div(F.log_softmax(logits,dim=1),q,reduction='none',log_target=True).sum(1)
    kl=(kl*wt).sum()*TEMP**2
    gap=((h-ref).square().sum(2)*aux).sum(1).mean()
    return kl+gap*2.,kl,gap


@torch.no_grad()
def fit(x,m,a,writer,steps,keep):
    assert a.ndim==2 and len(a)>4 and steps>0 and 0 in keep and max(keep)==steps
    obs=observations(x,m,a,writer)
    words=obs[-1]
    scores,h=signals(x,obs,a)
    ref=(F.log_softmax(scores,dim=-1),h)
    weight=[]
    for w in words:
        n=len(w['ids'])
        # Half the mass on the first token, the rest uniformly on all tokens.
        row=[.5/n]*n
        row[0]+=.5
        weight+=row
    wt=torch.tensor(weight,device=a.device)/len(words)
    aux=torch.cat((wt*.6,wt.new_tensor([.2,.05,.05,.05,.05])))
    assert abs(float(aux.sum())-1)<1.e-5 and len(aux)==h.size(1)
    edges=uniform(len(a),4)
    start=torch.stack([a[i:j].float().mean(0) for i,j in zip(edges[:-1],edges[1:])])
    scale=a.float().square().mean().clamp_min(1.e-12).sqrt()
    direction=torch.zeros_like(start,requires_grad=True)
    opt=torch.optim.Adam([direction],lr=.03,betas=(.9,.98),eps=1.e-9)
    curve=[]
    snapshots={}
    for i in range(steps+1):
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            z=(start+scale*direction).to(x.dtype)
            err,token,gap=loss(signals(x,obs,z,edges),ref,wt,aux)
            curve.append(torch.stack([err,token,gap]).detach())
            if i in keep:
                snapshots[i]=z.detach().contiguous().clone()
            if i==steps:break
            err.backward()
        opt.param_groups[0]['lr']=.03*(.08+.92*math.cos(.5*math.pi*i/steps)**2)
        opt.step()
    curve=torch.stack(curve)
    assert torch.isfinite(curve).all()
    return snapshots,curve,words
