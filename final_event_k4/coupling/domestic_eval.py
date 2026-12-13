"""On unmixed recordings keep the same speech question for both writing prompts."""
import sys
import gzip
import json
import os
from pathlib import Path

import torch
from domestic_plan import N,domestic_lock
from pairing import ARMS,D,MODELS,SEEDS,ORIGINAL,read,sha,save
from train import run,start,save_gz
from evaluate import score,load_data

def score_record(x,c,verified,fitted,old):
    path=c['path']
    assert sha(Path(path))==verified[Path(path).name]['wave']
    stems=c['stems']
    prompts=[s+run.SUFFIX[i] for s in stems for i in (0,1)]
    full=score(x,[(x.audio(path),s) for s in prompts],limit=3)
    data=dict(path=path,full=full.reshape(3,2,2).tolist(),policy={},reference=[])
    for a in ARMS:
        outputs=[]
        for seed,weights in zip(SEEDS,fitted[a]):
            x.w.load_state_dict(weights)
            z=x.write(path,[None] if a=='blind' else stems[:2])
            values=score(x,[(v,p) for v in z for p in prompts]).reshape(len(z),3,2,2)
            if a=='blind': values=values.repeat(2,axis=0)
            outputs.append(dict(seed=seed,hashes=[run.tensor_id(v) for v in z],core=values.tolist()))
        data['policy'][a]=outputs
    for seed,(weights,d,u,t,_) in zip(ORIGINAL,old):
        x.w.load_state_dict(weights)
        z=x.write(path,stems[:2]).flatten(1)
        delta=z.flip(0)-z
        shift=delta@d
        control=shift.abs()*torch.where(delta@u>=0,1.,-1.)
        edit=z+shift[:,None]*d
        sham=z+control[:,None]*u
        assert ((edit-z.flip(0))@d).abs().max()<3e-4
        assert torch.allclose((edit-z).norm(dim=1),(sham-z).norm(dim=1),atol=5e-5,rtol=5e-4)
        states=(z,edit,sham)
        logits=score(x,[(v.view(4,-1),p) for matrix in states for v in matrix for p in prompts])
        data['reference'].append(dict(seed=seed,shift=shift.tolist(),control=control.tolist(),
            coord=(z@d-t).tolist(),hashes=[[run.tensor_id(v) for v in matrix] for matrix in states],
            core=logits.reshape(3,2,3,2,2).tolist()))
    x.prefix.cache_clear()
    x.audio.cache_clear()
    return data

@torch.no_grad()
def main(m):
    assert m in MODELS
    design=domestic_lock()
    groups=read(D/'domestic_sources.json')['groups']
    verified=read(D/'domestic_audio.json')['items']
    root=D/m/'domestic'
    root.mkdir(parents=True,exist_ok=True)
    x=start(m)
    fitted,old,_,_=load_data(m,x.device)
    files={}
    for i,g in enumerate(groups):
        p=root/f'{i:02d}.json.gz'
        if not p.exists():
            clips=[score_record(x,c,verified,fitted,old) for c in g]
            save_gz(dict(model=m,design=design,group=i,clips=clips),p)
        raw=json.loads(gzip.decompress(p.read_bytes()))
        assert (raw['model'],raw['design'],raw['group'])==(m,design,i)
        assert [c['path'] for c in raw['clips']]==[c['path'] for c in g]
        files[p.name]=sha(p)
        print(m,'DESED',i+1,'of',N,flush=True)
    save(root/'complete.json',dict(model=m,design=design,files=files,
        device=torch.cuda.get_device_name(),physical=os.environ['CUDA_VISIBLE_DEVICES'],
        peak_mib=torch.cuda.max_memory_allocated()//2**20))

if __name__=='__main__':
    main(sys.argv[1])
