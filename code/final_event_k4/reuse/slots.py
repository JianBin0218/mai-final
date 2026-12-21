"""Development-only experiments with four audio key/value positions per decoder layer.

Attention matching follows the local objective of Zweiger et al., arXiv 2602.16284.
We fit four time windows' log mass by a ridge correction to their mean keys and
fit value residuals against the corresponding normalized acoustic responses.
"""
import math
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache
from reader import prefix,prompts,run,current


def spans(t,m=4,protect=False):
    if protect:
        return [0,1]+[1+(t-2)*j//(m-2) for j in range(1,m-2)]+[t-1,t]
    return [t*j//m for j in range(m+1)]


def shared_prefix(x):
    pre,_=x.template(None)
    cache=x.m.lm.model(inputs_embeds=pre[None],use_cache=True).past_key_values.to_legacy_cache()
    return cache


def catkv(pre,after):
    return tuple(tuple(torch.cat((v,w[None].to(v.dtype)),2) for v,w in zip(old,new))
                 for old,new in zip(pre,after))


def read_hidden(x,kv,sequences,positions,counts=None):
    b=len(sequences)
    values=pad_sequence(sequences,batch_first=True)
    n=values.size(1)
    length=kv[0][0].size(2)
    pkg=DynamicCache.from_legacy_cache(tuple((k.expand(b,-1,-1,-1),v.expand(b,-1,-1,-1)) for k,v in kv))
    pos=torch.arange(positions,positions+n,device=x.device)[None].expand(b,n)
    mask=None
    if counts is not None:
        # Multiply each reduced audio position's unnormalized attention weight by
        # the number of frames it represents. Add a separate causal suffix mask.
        mask=values.new_zeros(n,length+n)
        mask[:,length-len(counts):length]=torch.tensor(counts,device=x.device,dtype=torch.float).log().to(mask.dtype)
        mask-=math.log(max(counts))
        mask[:,length:].masked_fill_(torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1),torch.finfo(mask.dtype).min)
        mask=mask[None,None].expand(b,1,n,length+n)
    hidden=x.m.lm.model(inputs_embeds=values,position_ids=pos,past_key_values=pkg,
                        attention_mask=mask,use_cache=True).last_hidden_state
    return hidden


def fixed_probes(x,kv,w=None):
    """Capture post-rotation query vectors produced by generic scaffolds."""
    originals=['Can you hear a sound?'+run.SUFFIX[0],'Can you hear an event?'+run.SUFFIX[1]]
    seqs=[x.template(q)[1] for q in originals]
    if w is not None:
        seqs.append(torch.cat((x.template('Can you hear anything?')[1],w['tokens'].to(x.dtype))))
    active=[i for j,s in enumerate(seqs) for i in range(j*max(map(len,seqs)),j*max(map(len,seqs))+len(s))]
    queries=[]
    angles=[]
    handles=[]
    def capture(module,inputs,out):queries.append(out.detach())
    def rotation(module,inputs,out):angles.append(out)
    model=x.m.lm.model
    try:
        for layer in model.layers:
            handles.append(layer.self_attn.q_proj.register_forward_hook(capture))
        handles.append(model.rotary_emb.register_forward_hook(rotation))
        read_hidden(x,kv,seqs,kv[0][0].size(2))
    finally:
        for h in handles:h.remove()
    assert len(queries)==len(kv) and len(angles)==1
    c,s=angles[0]
    if c.ndim==4:
        assert c.size(0)==3 and torch.equal(c[0],c[1]) and torch.equal(c[1],c[2])
        c,s=c[0],s[0]
    q=torch.stack(queries)
    depth,b,n,width=q.shape
    heads=kv[0][0].size(1)
    d=kv[0][0].size(-1)
    groups=width//(heads*d)
    assert c.shape==s.shape==(b,n,d)
    q=q.view(depth,b,n,heads*groups,d)
    u,v=q.chunk(2,-1)
    q=q*c[None,:,:,None]+torch.cat((-v,u),-1)*s[None,:,:,None]
    q=q.flatten(1,2)[:,active].view(depth,-1,heads,groups,d)
    return q.permute(0,2,1,3,4).flatten(2,3).contiguous()


def ridge(x,y,strength):
    # Solve for a correction with scale-free ridge. Independent fits by head.
    size=x.size(-1)
    xt=x.transpose(-1,-2)
    cov=xt@x
    lam=cov.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1.e-6)*strength
    cov.diagonal(dim1=-2,dim2=-1).add_(lam[...,None])
    return torch.linalg.solve_ex(cov,xt@y,check_errors=False)[0]


def match(k,v,qs,edges,rk=.5,rv=.04):
    assert k.shape==v.shape and k.ndim==3
    intervals=list(zip(edges,edges[1:]))
    key=torch.stack([k[:,i:j].mean(1) for i,j in intervals],1)
    val=torch.stack([v[:,i:j].mean(1) for i,j in intervals],1)
    if qs is None:return key,val
    q=qs/math.sqrt(k.size(-1))
    full=q@k.transpose(1,2)
    mult=full.new_tensor([j-i for i,j in intervals]).log()
    if rk is not None:
        goal=torch.stack([full[:,:,i:j].logsumexp(-1) for i,j in intervals],-1)
        err=goal-(q@key.transpose(1,2)+mult)
        key=key+ridge(q,err,rk).transpose(1,2)
    if rv is not None:
        target=full.softmax(-1)@v
        mass=(q@key.transpose(1,2)+mult).softmax(-1)
        val=val+ridge(mass,target-mass@val,rv)
    return key,val


def shrink(kv,t,edges,qs=None,rk=.5,rv=.04,chunk=4):
    """[layer, key-or-value, KV head, compressed time, channel]. No future prompts."""
    d=kv[0][0].size(-1)
    heads=kv[0][0].size(1)
    out=[]
    for start in range(0,len(kv),chunk):
        rows=kv[start:start+chunk]
        k,v=(torch.cat([r[j][:,:,-t:] for r in rows]).flatten(0,1).float() for j in (0,1))
        q=None if qs is None else qs[start:start+chunk].flatten(0,1).float()
        z=match(k,v,q,edges,rk,rv)
        out.append(torch.stack([a.reshape(len(rows),heads,len(edges)-1,d) for a in z],1))
    features=torch.cat(out)
    assert features.isfinite().all()
    return features


def direct_and_write(x,kv,qs,weights,positions,counts):
    sentences=[x.template(q)[1] for q in prompts(qs)]
    zseq=[torch.cat((x.template(q)[1],w['tokens'].to(x.dtype))) for w in weights for q in qs]
    states=read_hidden(x,kv,sentences+zseq,positions,counts)
    vec=torch.stack([states[j,len(v)-1] for j,v in enumerate(sentences)])
    direct=torch.nn.functional.linear(vec,x.head).float().view(len(qs),2,2)
    latents=torch.stack([states[j+len(sentences),len(v)-4:len(v)] for j,v in enumerate(zseq)])
    latents=latents.view(len(weights),len(qs),4,-1).float()
    scale=torch.stack([v['scale'] for v in weights])[:,None,None]
    bias=torch.stack([v['bias'] for v in weights])[:,None,None]
    return direct,latents*scale+bias


def ask(x,kv,stems,weights,positions,counts):
    a,z=direct_and_write(x,kv,stems,weights,positions,counts)
    b=current(x,z,stems)
    assert a.isfinite().all() and b.isfinite().all()
    return dict(direct=a.tolist(),rebind=b.tolist())
