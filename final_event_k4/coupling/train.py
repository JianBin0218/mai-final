"""Train paired writers. The native model is frozen. Run only via dispatch.py."""
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pairing import ARMS,D,K,MODELS,SEEDS,check,lock,read,save,sha
sys.path.insert(0,str((K/'repair').resolve()))
from experiment import configure,load_model,run

def start(model):
    assert len(os.sched_getaffinity(0))<=4 and torch.cuda.device_count()==1
    configure()
    prop=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(21500*2**20/prop.total_memory,0)
    x,meta,_=load_model(model)
    if model=='qwen':
        # Only the per-instance audio and prefix caches are used.
        x.m.cache_dir=None
    assert run.SEED==17 and not any(v.requires_grad for v in x.m.lm.parameters())
    rev=meta.get('model_revision',meta.get('revision'))
    assert rev==read(D/'fit_design.json')['revisions'][model]
    return x

def state_hash(x):
    return {k:run.tensor_id(v) for k,v in x.w.state_dict().items()}

def save_gz(data,path):
    temp=path.with_suffix('.part')
    temp.write_bytes(gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':')).encode(),
                                   compresslevel=4,mtime=0))
    temp.replace(path)

@torch.no_grad()
def initial_state(x,train,seed,std):
    # Explicitly reset all 6h parameters, including any loaded historical values.
    torch.manual_seed(seed)
    x.w.tokens.copy_(torch.randn_like(x.w.tokens)*std)
    x.w.scale.fill_(1.)
    x.w.bias.zero_()
    probes=train[::12]
    h=torch.cat([x.write(c['path'],[None])[0] for c in probes])
    a=torch.cat([x.audio(c['path']).float() for c in probes])
    x.w.scale.copy_(a.square().mean(0).sqrt()/h.square().mean(0).sqrt().clamp_min(1e-6))
    assert torch.isfinite(x.w.scale).all()
    return {k:v.detach().clone() for k,v in x.w.state_dict().items()}

def train_arm(x,train,seq,arm):
    opt=torch.optim.AdamW(x.w.parameters(),lr=0.001,weight_decay=0.)
    losses=[]
    hits=[]
    then=time.monotonic()
    for step,s in enumerate(seq):
        c=train[s['i']]
        stems=[q['stem'] for q in c['questions']]
        texts=[q+run.SUFFIX[o] for q,o in zip(stems,s['orders'])]
        y=[o if q['yes'] else 1-o for q,o in zip(c['questions'],s['orders'])]
        opt.zero_grad(set_to_none=True)
        states=x.write(c['path'],[None] if arm=='blind' else stems)
        z=states[s['writer'][arm]]
        logits=x.read(z,texts)
        targets=torch.tensor(y,device=x.device)
        loss=F.cross_entropy(logits,targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(x.w.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        hits.append(int((logits.argmax(1)==targets).sum()))
        if (step+1)%96==0:
            print(arm,step+1,'mean loss',round(sum(losses[-96:])/96,5),
                  'seconds',round(time.monotonic()-then,1),flush=True)
    x.w.zero_grad(set_to_none=True)
    return dict(losses=losses,correct=hits,elapsed=time.monotonic()-then)

@torch.no_grad()
def training_audit(x,train,arm,out):
    # Final checkpoint. Each writing question is read with every question, both layouts.
    data=[]
    for c in train:
        stems=[q['stem'] for q in c['questions']]
        z=x.write(c['path'],[None] if arm=='blind' else stems)
        prompts=[s+run.SUFFIX[o] for s in stems for o in (0,1)]
        output=x.read([v for v in z for _ in prompts],prompts*len(z))
        assert torch.isfinite(output).all()
        data.append(output.reshape(len(z),4,2,2).tolist())
    save_gz(data,out)

def main(model):
    assert model in MODELS
    design=lock()
    print('Training',model,design,flush=True)
    train=read(D/'training.json')
    plans=read(D/'schedules.json')
    x=start(model)
    x.w.requires_grad_(True)
    assert set(dict(x.w.named_parameters()))=={'tokens','scale','bias'}
    assert sum(p.numel() for p in x.w.parameters())==6*x.m.embed.embedding_dim
    std=x.m.embed.weight.detach().float().std().item()
    root=D/model/'fit'
    results={}
    for idx,seed in enumerate(SEEDS):
        seq=plans[str(seed)]['sequence']
        check(seq,train)
        folder=root/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        initial=initial_state(x,train,seed,std)
        initial_ids=state_hash(x)
        # Rotate arm execution order across seeds. No optimizer state is reused.
        for arm in ARMS[idx%len(ARMS):]+ARMS[:idx%len(ARMS)]:
            print(model,seed,arm,flush=True)
            ck,report,audit=(folder/(arm+ext) for ext in ('.pt','.json','-train.json.gz'))
            if not report.exists():
                x.w.load_state_dict(initial)
                assert state_hash(x)==initial_ids
                torch.manual_seed(seed)
                stats=train_arm(x,train,seq,arm)
                run.save({k:v.detach().cpu() for k,v in x.w.state_dict().items()},ck)
                training_audit(x,train,arm,audit)
                save(report,dict(model=model,seed=seed,arm=arm,design=design,initial=initial_ids,
                    state=state_hash(x),checkpoint=sha(ck),audit=sha(audit),**stats))
            r=read(report)
            assert (r['model'],r['arm'],r['seed'],r['design'])==(model,arm,seed,design)
            assert r['initial']==initial_ids and sha(ck)==r['checkpoint'] and sha(audit)==r['audit']
            assert len(r['losses'])==len(r['correct'])==384 and np.isfinite(r['losses']).all()
            results[str(report.relative_to(root))]=sha(report)
    assert len(results)==len(ARMS)*len(SEEDS)
    save(root/'complete.json',dict(model=model,design=design,files=results,
        device=torch.cuda.get_device_name(),physical=os.environ['CUDA_VISIBLE_DEVICES'],
        torch=torch.__version__,peak_mib=torch.cuda.max_memory_allocated()//2**20))

if __name__=='__main__':
    main(sys.argv[1])
