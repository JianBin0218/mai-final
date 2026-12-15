"""Repeat the readout comparison on the old controlled clips across all saved seeds."""
from worker import *
check_guard()
import torch
import numpy as np
from acoustic import state,check
from reader import ask,checkpoints,prefix,write_states,all_pairs,direct
from train import run,save_gz
from sources import sha,read,save
from pairing import SEEDS

@torch.no_grad()
def main(model):
    x=load_model(model)
    bank=state(model,x.device)
    params=checkpoints(model,SEEDS)
    root=C/'features'/model/'dev'
    dest=A/model/'development'
    dest.mkdir(parents=True,exist_ok=True)
    index=read(root/'complete.json')['records']
    files={}
    t=time.monotonic()
    for i,g in enumerate(read(D/'mixtures.json')['FSD'][:32]):
        rows=[]
        f=dest/f'{i:02d}.json.gz'
        for j,c in enumerate(g['clips'][::2]):
            name=str(4*i+j)
            p=root/(name+'.pt')
            assert sha(p)==index[name]['sha256'] and c['path']==index[name]['path']
            a=torch.load(p,map_location=x.device,weights_only=True)
            qs=c['stems']
            rec={}
            for mode in ['full','q4','q8','bf']:
                z=a if mode=='full' else check(a,mode,bank)
                cache=prefix(x,z)
                h=write_states(x,cache,qs,params)
                if mode in ('full','q4'):
                    result=all_pairs(x,h,qs)
                    assert result.shape==(6,4,4,2,2)
                    rec[mode]=result.tolist()
                else:
                    from reader import current
                    rec[mode]=current(x,h,qs).tolist()
            rows.append(rec)
        save_gz(dict(group=i,clips=rows,model=model,seeds=list(SEEDS)),f)
        files[f.name]=sha(f)
        if i==0 or (i+1)%8==0:
            print(model,'training seeds, development groups',i+1,time.monotonic()-t,flush=True)
    save(dest/'complete.json',dict(model=model,seeds=SEEDS,files=files,seconds=time.monotonic()-t,
        peak_mib=torch.cuda.max_memory_allocated()//2**20))

if __name__=='__main__':main(sys.argv[1])
