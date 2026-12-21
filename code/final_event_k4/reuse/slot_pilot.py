"""Screen shorter read interfaces only on the earlier FSD development clips.

Intermediate keys/values in this screen are unquantized and exceed the byte
budget. A successful development screen still needs an actual on-disk code.
"""
from worker import A,C,D,check_guard,load_model
check_guard()
import time,sys,os,json
import numpy as np
import torch
from train import save_gz
from reader import checkpoints,prefix
from sources import read,sha,save
from slots import ask,catkv,fixed_probes,shared_prefix,shrink,spans

CASES=(
    ('unit4',4,False,'mean',False),
    ('mass4',4,False,'mean',True),
    ('outer4',4,True,'mean',True),
    ('val4',4,False,'values',True),
    ('fit4',4,False,'fit',True),
    ('edge4',4,True,'fit',True),
    ('fit8',8,False,'fit',True),
    ('fit16',16,False,'fit',True)
)


@torch.no_grad()
def main(model):
    x=load_model(model)
    start=time.perf_counter()
    weights=checkpoints(model,[17])
    pre=shared_prefix(x)
    n0=pre[0][0].size(2)
    root=C/'features'/model/'dev'
    meta=read(root/'complete.json')
    source=read(D/'mixtures.json')['FSD'][:12]
    dest=A/model/'slot_pilot'
    dest.mkdir(exist_ok=True)
    files={}
    for i,group in enumerate(source):
        f=dest/f'{i:02}.json.gz'
        if f.exists():raise RuntimeError('Use a new output directory for a repeated development screen')
        rows=[]
        for j,c in enumerate(group['clips'][::2]):
            index=str(4*i+j)
            entry=meta['records'][index]
            path=root/(index+'.pt')
            assert c['path']==entry['path'] and sha(path)==entry['sha256']
            x0=torch.load(path,map_location=x.device,weights_only=True)
            kv=prefix(x,x0)
            t=len(x0)
            n=n0+t
            probes=fixed_probes(x,kv,weights[0])
            assert probes.isfinite().all()
            row=dict(full=ask(x,kv,c['stems'],weights,n,None))
            for name,count,protect,kind,mass in CASES:
                edges=spans(t,count,protect)
                z=shrink(kv,t,edges,probes if kind!='mean' else None,rk=None if kind=='values' else .5)
                count_bias=np.diff(edges).tolist() if mass else None
                row[name]=ask(x,catkv(pre,z),c['stems'],weights,n,count_bias)
                row[name]['bytes']=z.numel()*2
            rows.append(row)
        save_gz(dict(model=model,group=i,clips=rows),f)
        files[f.name]=sha(f)
        print(model,i+1,'in',round(time.perf_counter()-start,1),'s, peak MiB',
              torch.cuda.max_memory_allocated()//2**20,flush=True)
    save(dest/'complete.json',dict(model=model,files=files,cases=CASES,seed=17,
        inputs={p:sha(A/p) for p in ('slots.py','slot_pilot.py')},seconds=time.perf_counter()-start))
if __name__=='__main__':main(sys.argv[1])
