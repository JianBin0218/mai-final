"""Four independent native BF16 vectors, within-record supervision on old clips."""
from worker import A,C,D,check_guard,load_model
check_guard()
import gzip
import sys
import time
import json
import torch
from train import save_gz,run
from design import read,sha,save
from reader import checkpoints,direct,ask
from window_fit import fit,layout

PINS=('window_fit.py','window_pilot.py','trace_memory.py','generate.py','open_design.py',
      'reader.py','WINDOWS.md','test_window_fit.py')


@torch.no_grad()
def encode(x,m,a,writer,settings):
    # No evaluation template or target enters the call to fit.
    torch.cuda.synchronize()
    t=time.perf_counter()
    z,hist,words=fit(x,m,a,writer,settings)
    torch.cuda.synchronize()
    seconds=time.perf_counter()-t
    packets={k:v.contiguous().view(torch.uint8).flatten().clone() for k,v in z.items()}
    assert all(len(v)==8*x.m.embed.embedding_dim for v in packets.values())
    return packets,dict(curve=hist.sum(1).tolist(),parts=hist.tolist(),seconds=seconds,probes=words,
                          ids={str(k):run.tensor_id(v) for k,v in packets.items()})


@torch.no_grad()
def readout(x,packets,weights,questions):
    out={}
    for k,data in packets.items():
        restored=data.view(torch.bfloat16).view(4,-1)
        one=direct(x,restored,questions)
        two=ask(x,restored,questions,weights)
        assert one.isfinite().all() and one.shape==(4,2,2)
        assert two.isfinite().all() and two.shape==(1,4,2,2)
        out[str(k)]=dict(direct=one.tolist(),rebind=two.tolist())
    return out


@torch.no_grad()
def main(m,mode):
    x=load_model(m)
    n=12
    params=checkpoints(m,[17])
    cfg=layout(mode)
    data=C/'features'/m/'dev'
    original=read(data/'complete.json')['records']
    folder=A/m/'trace'/cfg['start']
    folder.mkdir(exist_ok=True,parents=True)
    job=dict(model=m,settings=cfg,n=n,seed=17,batch=1,programs={p:sha(A/p) for p in PINS},
             features=sha(data/'complete.json'))
    files={}
    t=time.monotonic()
    for i,row in enumerate(read(D/'mixtures.json')['FSD'][:n]):
        f=folder/f'{i:02d}.json.gz'
        if not f.exists():
            logs=[]
            for j,c in enumerate(row['clips'][::2]):
                idx=str(4*i+j)
                file=data/(idx+'.pt')
                assert c['path']==original[idx]['path'] and sha(file)==original[idx]['sha256']
                a=torch.load(file,weights_only=True,map_location=x.device)
                assert a.ndim==2 and a.dtype==torch.bfloat16
                packets,stats=encode(x,m,a,params[0],cfg)
                del a
                stats['read']=readout(x,packets,params,c['stems'])
                logs.append(stats)
            save_gz(dict(job=job,group=i,clips=logs),f)
        raw=json.loads(gzip.decompress(f.read_bytes()))
        assert raw['job']==job and raw['group']==i and len(raw['clips'])==4
        files[f.name]=sha(f)
        print(m,mode,i+1,'time',round(time.monotonic()-t,2),'MiB',
              torch.cuda.max_memory_allocated()//2**20,flush=True)
    save(folder/'complete.json',dict(job=job,files=files,seconds=time.monotonic()-t,
         peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':main(*sys.argv[1:])
