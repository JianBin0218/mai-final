"""Score two independent pairs of binary questions for each saved state."""
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from pairing import ARMS,C,D,K,MODELS,NUM,SEEDS,ORIGINAL,archive_paths,read,save,sha
from read_plan import prompts,score_lock
from train import run,start,save_gz

def unit(v):
    assert v.norm().item()>0.01
    return v/v.norm()

def load_data(m,device):
    def load(path):
        return torch.load(path,map_location=device,weights_only=True)
    fitted={a:[load(D/m/'fit'/str(s)/(a+'.pt')) for s in SEEDS] for a in ARMS}
    old=[]
    for seed in ORIGINAL:
        ckpt,direction,decoder=archive_paths(m,seed)
        bundle=load(direction)
        with np.load(decoder,allow_pickle=False) as bank:
            assert str(bank['checkpoint'])==sha(ckpt) and int(bank['seed'])==seed
            ridge={q:(w,b) for q,w,b in zip(bank['labels'],bank['ridge'],bank['ridge_bias'])}
        assert len(ridge)==49
        old.append((load(ckpt),bundle['axis'],bundle['sham'],bundle['threshold'],ridge))
    d=torch.stack([r[1] for r in old])
    u=torch.stack([r[2] for r in old])
    common=unit(d.mean(0))
    v=u.mean(0)
    control=unit(v-v.dot(common)*common)
    assert common.dot(control).abs()<1e-5
    diagnostic=dict(cosines=(d@d.T).tolist(),norm=d.mean(0).norm().item(),sham_cosines=(u@u.T).tolist(),
                    axis=run.tensor_id(common),sham=run.tensor_id(control))
    return fitted,old,(common,control),diagnostic

def change(z,d,u):
    assert z.ndim==2 and len(z)==4
    donor=z[[1,0,3,2]]
    delta=donor-z
    shift=delta@d
    control=shift.abs()*torch.where(delta@u>=0,1.,-1.)
    edit=z+shift[:,None]*d
    sham=z+control[:,None]*u
    assert torch.allclose((edit-z).norm(dim=1),(sham-z).norm(dim=1),atol=5e-5,rtol=5e-4)
    assert ((edit-donor)@d).abs().max()<3e-4
    assert ((sham-z)@d).abs().max()<3e-4
    return edit,sham,shift,control

def score(x,calls,limit=64):
    output=[]
    for i in range(0,len(calls),limit):
        states,texts=zip(*calls[i:i+limit])
        h=x.read(states,texts)
        assert h.shape==(len(states),2) and torch.isfinite(h).all()
        output.append(h)
    return torch.cat(output).cpu().numpy()

def other(w):
    return (2,3) if w<2 else (0,1)

def views(x,z,texts):
    return [(z.view(4,-1),text) for text in texts]

def treatment(x,c,writers,readers,arm,ckpts,axis,store):
    out=[]
    for seed,params in zip(SEEDS,ckpts):
        x.w.load_state_dict(params)
        z=x.write(c['path'],[None] if arm=='blind' else writers[0]).flatten(1)
        if arm=='blind':
            z=z.expand(4,-1).contiguous()
        edit,sham,shift,control=change(z,*axis)
        calls=[]
        for w in range(4):
            calls.extend(views(x,z[w],(s for pair in readers[0] for s in pair)))
            for mat in (edit,sham):
                calls.extend(views(x,mat[w],(s for t in other(w) for s in readers[0][t])))
        assert len(calls)==64
        if arm=='blind':
            # One state, one set of scores. Duplicate outputs for the four equivalent writes.
            base=score(x,calls[:8]).reshape(4,2,2)
            raw=np.stack([np.concatenate([base,base[list(other(w))],base[list(other(w))]])
                          for w in range(4)]).reshape(4,16,2)
        else:
            raw=score(x,calls).reshape(4,16,2)
        out.append(dict(seed=seed,core=raw[:,:8].reshape(4,4,2,2).tolist(),
            bridge=raw[:,8:].reshape(4,2,2,2,2).tolist(),coordinate=(z@axis[0]).tolist(),
            shift=shift.tolist(),control=control.tolist(),
            hashes=[run.tensor_id(row) for row in z]))
        store.append(z.cpu().numpy()[:1 if arm=='blind' else 4])
    return out

def reference(x,c,writers,readers,old,store):
    out=[]
    for seed,(ck,d,u,t,bank) in zip(ORIGINAL,old):
        x.w.load_state_dict(ck)
        all_z=x.write(c['path'],[q for block in writers for q in block]).reshape(3,4,-1)
        coord=all_z@d-t
        z=all_z[0]
        edit,sham,shift,control=change(z,d,u)
        center=z-coord[0][:,None]*d
        mats=(z,edit,sham,center)
        values=np.stack([v.cpu().numpy() for v in mats])
        weights=np.stack([bank[q][0] for q in c['stems']])
        bias=np.array([bank[q][1] for q in c['stems']])
        linear=(values@weights.T)+bias
        ridge=np.stack([linear[:,w,list(other(w))] for w in range(4)])
        assert ridge.shape==(4,4,2)
        by_writer=[]
        for w in range(4):
            calls=[]
            for mat in mats[:3]:
                for form in range(4):
                    targets=range(4) if form==0 else other(w)
                    calls.extend(views(x,mat[w],(s for j in targets for s in readers[form][j])))
            assert len(calls)==60
            by_writer.append(score(x,calls).reshape(3,20,2))
        raw=np.stack(by_writer)
        extra=[pair for block in all_z[1:] for row in block
               for pair in views(x,row,(s for pair in readers[0] for s in pair))]
        assert len(extra)==64
        out.append(dict(seed=seed,coord=coord.tolist(),shift=shift.tolist(),control=control.tolist(),
            hashes=[[run.tensor_id(row) for row in mat] for mat in mats],
            core=raw[:,:,:8].reshape(4,3,4,2,2).tolist(),
            read=raw[:,:,8:].reshape(4,3,3,2,2,2).tolist(),
            write=score(x,extra).reshape(2,4,4,2,2).tolist(),ridge=ridge.tolist()))
        store.append(all_z.cpu().numpy())
    return out

def score_clip(x,c,fitted,old,axis):
    assert sha(Path(c['path']))==c['wave']
    writers,readers=prompts(c)
    for t in range(4):
        assert readers[0][t]==[writers[0][t]+run.SUFFIX[o] for o in (0,1)]
    audio=x.audio(c['path'])
    full=score(x,[(audio,s) for form in readers for pair in form for s in pair],limit=4)
    store={}
    result=dict(path=c['path'],full=full.reshape(4,4,2,2).tolist(),policy={})
    for arm in ARMS:
        result['policy'][arm]=treatment(x,c,writers,readers,arm,fitted[arm],axis,store.setdefault(arm,[]))
    result['ref']=reference(x,c,writers,readers,old,store.setdefault('ref',[]))
    x.prefix.cache_clear()
    x.audio.cache_clear()
    return result,{k:np.stack(v) for k,v in store.items()}

@torch.no_grad()
def main(model):
    assert model in MODELS
    design=score_lock()
    print('Reading',model,design,flush=True)
    folder=D/model/'test'
    folder.mkdir(parents=True,exist_ok=True)
    cache=C/'states'/model
    cache.mkdir(parents=True,exist_ok=True)
    x=start(model)
    fitted,old,axis,diagnostic=load_data(model,x.device)
    files={}
    states={}
    for tag,groups in read(D/'mixtures.json').items():
        for num,g in enumerate(groups):
            key=f'{tag}-{num:02d}'
            dest=folder/(key+'.json.gz')
            raw=cache/(key+'.npz')
            if not dest.exists():
                scores,arrays=zip(*(score_clip(x,c,fitted,old,axis) for c in g['clips']))
                with raw.with_suffix('.part').open('wb') as stream:
                    np.savez(stream,**{k:np.stack([block[k] for block in arrays]) for k in arrays[0]})
                raw.with_suffix('.part').replace(raw)
                save_gz(dict(model=model,design=design,tag=tag,group=num,clips=scores,
                             cache_sha256=sha(raw),directions=diagnostic),dest)
            data=json.loads(gzip.decompress(dest.read_bytes()))
            assert (data['model'],data['design'],data['tag'],data['group'])==(model,design,tag,num)
            assert [c['path'] for c in data['clips']]==[c['path'] for c in g['clips']]
            assert data['directions']==diagnostic
            assert data['cache_sha256']==sha(raw)
            files[dest.name]=sha(dest)
            states[raw.name]=data['cache_sha256']
            print(model,key,len(files),'of',sum(NUM.values()),flush=True)
    save(folder/'complete.json',dict(model=model,design=design,files=files,states=states,
        device=torch.cuda.get_device_name(),physical=os.environ['CUDA_VISIBLE_DEVICES'],
        peak_mib=torch.cuda.max_memory_allocated()//2**20,directions=diagnostic))

if __name__=='__main__':
    main(sys.argv[1])
