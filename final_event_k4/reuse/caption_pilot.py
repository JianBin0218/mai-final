"""Fit four reusable BF16 positions with generic caption distributions on old data."""
from worker import A,C,D,check_guard,load_model
check_guard()
import gzip,sys,time,json
import torch
from train import save_gz,run
from design import read,sha,save
from positions import uniform,SIZES
from position_decoder import read as query
from reader import checkpoints
from caption_fit import fit,PROMPTS,TEMP


@torch.no_grad()
def pilot(model):
    x=load_model(model)
    n=12
    weights=checkpoints(model,[17])
    settings=dict(start='caption',steps=40,keep=[0,8,20,40],lr=.03,probes=list(PROMPTS),temperature=TEMP)
    records=C/'features'/model/'dev'
    saved=read(records/'complete.json')['records']
    dest=A/model/'trace'/'caption'
    dest.mkdir(exist_ok=True,parents=True)
    files={}
    job=dict(model=model,settings=settings,seed=17,batch=1,n=n,
            programs={p:sha(A/p) for p in ('caption_fit.py','caption_pilot.py','generate.py',
                     'reader.py','position_decoder.py','positions.py','open_design.py','CAPTION.md')},
            features=sha(records/'complete.json'))
    then=time.perf_counter()
    for i,group in enumerate(read(D/'mixtures.json')['FSD'][:n]):
        f=dest/f'{i:02}.json.gz'
        if not f.exists():
            rows=[]
            for j,c in enumerate(group['clips'][::2]):
                idx=str(i*4+j)
                p=records/(idx+'.pt')
                assert c['path']==saved[idx]['path'] and sha(p)==saved[idx]['sha256']
                audio=torch.load(p,map_location=x.device,weights_only=True)
                assert audio.dtype==torch.bfloat16 and len(audio)==SIZES[model]
                torch.cuda.synchronize()
                t=time.perf_counter()
                z,hist,words=fit(x,model,audio,weights[0],settings['steps'],settings['keep'])
                torch.cuda.synchronize()
                cost=time.perf_counter()-t
                # Only four BF16 vectors and the fixed corpus length reach each call.
                ans={}
                ids={}
                for step,y in z.items():
                    data=y.contiguous().view(torch.uint8).flatten()
                    assert len(data)==x.m.embed.embedding_dim*8
                    restored=data.clone().view(torch.bfloat16).view(4,-1)
                    ids[str(step)]=run.tensor_id(restored)
                    edges=uniform(SIZES[model],4)
                    values={k:query(x,restored,c['stems'],weights,edges,True,k) for k in ['direct','rebind']}
                    assert all(v.isfinite().all() and v.shape==(1,4,2,2) for v in values.values())
                    ans[str(step)]=dict(direct=values['direct'][0].tolist(),rebind=values['rebind'].tolist())
                rows.append(dict(curve=hist[:,0].tolist(),parts=hist[:,1:].tolist(),seconds=cost,
                                 read=ans,ids=ids,probes=words))
            save_gz(dict(job=job,group=i,clips=rows),f)
        raw=json.loads(gzip.decompress(f.read_bytes()))
        assert raw['job']==job and raw['group']==i and len(raw['clips'])==4
        files[f.name]=sha(f)
        print(model,'caption groups',i+1,'time',round(time.perf_counter()-then,2),
              'peak',torch.cuda.max_memory_allocated()//2**20,flush=True)
    save(dest/'complete.json',dict(job=job,files=files,seconds=time.perf_counter()-then,
        peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':pilot(sys.argv[1])
