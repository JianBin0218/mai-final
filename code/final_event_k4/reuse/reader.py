"""Bind the current question to a decoded acoustic prefix, then ask the ordinary 4-position reader."""
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache
from worker import D
from train import run
from sources import sha,read


def checkpoints(model,seeds,arm='matched',device='cuda'):
    folder=D/model/'fit'
    state=[]
    for s in seeds:
        path=folder/str(s)/(arm+'.pt')
        assert sha(path)==read(path.with_suffix('.json'))['checkpoint']
        state.append(torch.load(path,map_location=device,weights_only=True))
    return state


def prefix(x,acoustic):
    pre,_=x.template(None)
    values=torch.cat((pre,acoustic.to(x.dtype)))[None]
    result=x.m.lm.model(inputs_embeds=values,use_cache=True)
    return result.past_key_values.to_legacy_cache()


def write_states(x,cache,stems,params):
    """Return independent calls, vectorized over seeds and questions. No other question is visible."""
    values=[]
    for param in params:
        for q in stems:
            values.append(torch.cat((x.template(q)[1],param['tokens'].to(x.dtype))))
    b=len(values)
    kv=DynamicCache.from_legacy_cache(tuple((k.expand(b,-1,-1,-1),v.expand(b,-1,-1,-1)) for k,v in cache))
    states=x.m.lm.model(inputs_embeds=pad_sequence(values,batch_first=True),past_key_values=kv,use_cache=True).last_hidden_state
    z=torch.stack([states[i,len(v)-4:len(v)].float() for i,v in enumerate(values)])
    z=z.view(len(params),len(stems),4,-1)
    scale=torch.stack([v['scale'] for v in params]).view(len(params),1,1,-1)
    bias=torch.stack([v['bias'] for v in params]).view(len(params),1,1,-1)
    return z*scale+bias


def native(x,values,texts,bs=48):
    assert len(values)==len(texts)
    out=torch.cat([x.read(values[i:i+bs],texts[i:i+bs]) for i in range(0,len(values),bs)])
    return out


def prompts(stems):
    return [s+run.SUFFIX[j] for s in stems for j in (0,1)]


def direct(x,a,stems):
    texts=prompts(stems)
    return native(x,[a]*len(texts),texts,4 if a is not None and len(a)>32 else 48).view(len(stems),2,2)


def current(x,states,stems):
    v=[z for seed in states for z in seed for _ in (0,1)]
    return native(x,v,prompts(stems)*len(states)).view(len(states),len(stems),2,2)


def all_pairs(x,states,stems):
    texts=prompts(stems)
    v=[z for seed in states for z in seed for _ in texts]
    return native(x,v,texts*(len(states)*states.size(1))).view(len(states),states.size(1),len(stems),2,2)


def ask(x,a,queries,params):
    states=write_states(x,prefix(x,a),queries,params)
    return current(x,states,queries)
