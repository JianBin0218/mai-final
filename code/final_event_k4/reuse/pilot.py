"""Exploration on the old FSD50K development mixtures only."""
from worker import *
check_guard()
import numpy as np
import torch
import acoustic as codec
from reader import ask,checkpoints,direct
from train import run,save_gz
from sources import read,sha,save

@torch.no_grad()
def main(model):
    x=load_model(model)
    t=time.monotonic()
    pca=codec.state(model,x.device)
    legacy=codec.state(model,x.device,True)
    params=checkpoints(model,[17])
    dest=A/model/'pilot'
    dest.mkdir(exist_ok=True)
    root=C/'features'/model/'dev'
    groups=read(D/'mixtures.json')['FSD'][:32]
    index=read(root/'complete.json')['records']
    variants=['full','pool4','legacy','bf','q8','q4']
    if model=='qwen':variants+=['bf_64','bf_128','q4_128']
    files={}
    for i,g in enumerate(groups):
        output=[]
        f=dest/f'{i:02d}.json.gz'
        for j,c in enumerate(g['clips'][::2]):
            name=str(4*i+j)
            cache=root/(name+'.pt')
            a=torch.load(cache,map_location=x.device,weights_only=True).contiguous()
            assert index[name]['path']==c['path'] and sha(cache)==index[name]['sha256']
            qs=c['stems']
            one={}
            for mode in variants:
                z=a if mode=='full' else codec.check(a,mode,legacy if mode=='legacy' else pca)
                pred=ask(x,z,qs,params)
                r={'late':pred[0].tolist(),'n':len(z)}
                if mode in ('full','bf','q4','legacy','pool4'):
                    r['direct']=direct(x,z,qs).tolist()
                if len(z)==len(a):r['relerr']=float((z.float()-a.float()).norm()/a.float().norm())
                one[mode]=r
                if i==0 and j==0 and mode=='full':
                    x.w.load_state_dict(params[0])
                    x.audio=lambda _:a
                    states=x.write(None,qs)
                    from reader import current
                    original=current(x,states[None],qs)
                    assert torch.equal(original,pred),(original,pred)
                    x.prefix.cache_clear()
            output.append(one)
        save_gz(dict(model=model,group=i,seed=17,clips=output),f)
        files[f.name]=sha(f)
        if (i+1)%4==0 or not i:
            print(model,'pilot',i+1,round(time.monotonic()-t,2),flush=True)
    save(dest/'complete.json',dict(files=files,model=model,seed=17,variants=variants,
        seconds=time.monotonic()-t,peak_mib=torch.cuda.max_memory_allocated()//2**20))

if __name__=='__main__':
    main(sys.argv[1])
