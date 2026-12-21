"""Screen one native four-vector construction on old development groups only."""
from worker import A,C,D,check_guard,load_model
check_guard()
import torch
import gzip,sys,os,time,json
from design import read,sha,save
from reader import checkpoints,direct,ask
from train import save_gz
from trace_memory import fit


@torch.no_grad()
def pilot(model,mode,n=12,bs=2):
    assert mode in ('pool','distinct') and 32>=n>0 and bs in (1,2,4)
    x=load_model(model)
    weights=checkpoints(model,[17])
    settings=dict(start=mode,steps=40,keep=[0,8,20,40],lr=.065)
    records=C/'features'/model/'dev'
    saved=read(records/'complete.json')['records']
    dest=A/model/'trace'/mode
    dest.mkdir(exist_ok=True,parents=True)
    files={}
    job=dict(model=model,settings=settings,seed=17,batch=bs,n=n,
            programs={p:sha(A/p) for p in ('trace_memory.py','trace_pilot.py','reader.py')},
            features=sha(records/'complete.json'))
    then=time.monotonic()
    for i,group in enumerate(read(D/'mixtures.json')['FSD'][:n]):
        f=dest/f'{i:02}.json.gz'
        if not f.exists():
            clips=group['clips'][::2]
            xs=[]
            for j,c in enumerate(clips):
                idx=str(i*4+j)
                p=records/(idx+'.pt')
                assert c['path']==saved[idx]['path'] and sha(p)==saved[idx]['sha256']
                xs.append(torch.load(p,map_location=x.device,weights_only=True))
            rows=[]
            for j in range(0,4,bs):
                audio=torch.stack(xs[j:j+bs])
                torch.cuda.synchronize()
                t=time.monotonic()
                z,hist=fit(x,audio,weights[0],settings)
                torch.cuda.synchronize()
                cost=time.monotonic()-t
                # Storage is literal BF16. No extra per-record fields are used by the reader.
                for r,c in enumerate(clips[j:j+bs]):
                    ans={}
                    for step,y in z.items():
                        data=y[r].contiguous().view(torch.uint8).flatten()
                        assert len(data)==x.m.embed.embedding_dim*8
                        restored=data.clone().view(torch.bfloat16).view(4,-1)
                        one=direct(x,restored,c['stems'])
                        two=ask(x,restored,c['stems'],weights)
                        assert one.isfinite().all() and two.isfinite().all()
                        ans[str(step)]=dict(direct=one.tolist(),rebind=two.tolist())
                    rows.append(dict(curve=hist[r].tolist(),seconds=cost/bs,read=ans))
            save_gz(dict(job=job,group=i,clips=rows),f)
        data=json.loads(gzip.decompress(f.read_bytes()))
        assert data['job']==job and data['group']==i
        files[f.name]=sha(f)
        print(model,mode,'groups',i+1,'time',round(time.monotonic()-then,2),
              'peak',torch.cuda.max_memory_allocated()//2**20,flush=True)
    save(dest/'complete.json',dict(job=job,files=files,seconds=time.monotonic()-then,
        peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':pilot(*sys.argv[1:3],*map(int,sys.argv[3:]))
