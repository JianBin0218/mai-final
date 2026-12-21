"""Read a literal four-input record and score two alternative source biases."""
from worker import A,C,check_guard,load_model
check_guard()
import json
import gzip
import sys
import time
import torch
import numpy as np
from anchors import job
from sources import sha,save,read,digest
from train import run,save_gz
from reader import checkpoints,direct,ask
from trace_memory import fit
from score import forbidden


@torch.no_grad()
def score(x,z,stems,params):
    # Chunk the questions, preserving independent causal histories.
    sides=[[],[]]
    for start in range(0,len(stems),16):
        q=stems[start:start+16]
        sides[0].append(direct(x,z,q))
        sides[1].append(ask(x,z,q,params)[0])
    out=torch.stack([torch.cat(y) for y in sides])
    assert out.shape==(2,len(stems),2,2) and out.isfinite().all()
    return out.float()


@torch.no_grad()
def pack(x,z,probes,params):
    # Last four BF16 scalars are removed from the features before any scoring.
    actual=z.contiguous().clone()
    actual[-1,-4:]=0.
    values=score(x,actual,probes,params)
    margin=(values[...,0]-values[...,1])*values.new_tensor([1.,-1.])
    assert margin.size(1)%2
    offset=margin.median(1).values.bfloat16()
    v=actual.clone()
    v[-1,-4:]=offset.flatten()
    data=v.contiguous().view(torch.uint8).flatten()
    assert len(data)==8*x.m.embed.embedding_dim
    return data,dict(probes=values.tolist(),offset=offset.float().tolist(),packet=run.tensor_id(data))


@torch.no_grad()
def restore(data):
    z=data.view(torch.bfloat16).view(4,-1).clone()
    off=z[-1,-4:].view(2,2).float()
    z[-1,-4:]=0.
    return z,off


@torch.no_grad()
def main(m):
    plan=job(m)
    stamp=digest(json.dumps(plan,sort_keys=True).encode())
    cfg=plan['roster']
    root=A/m/'anchored'
    cache=C/'anchored'/m
    root.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True,parents=True)
    source=C/'features'/m
    start=time.monotonic()
    x=load_model(m)
    x.audio=x.prefix=forbidden
    params=checkpoints(m,[plan['seed']])
    files={}
    for i in range(20):
        group=cfg['roster'][4*i:4*i+4]
        f=root/f'{i:02d}.json.gz'
        data=cache/f'{i:02d}.npy'
        if not f.exists():
            stage='train' if i<8 else 'dev'
            info=read(source/stage/'complete.json')['records']
            a=[]
            for r in group:
                idx=str(r['index'])
                p=source/stage/(idx+'.pt')
                assert info[idx]['path']==r['path'] and sha(p)==info[idx]['sha256']
                a.append(torch.load(p,weights_only=True,map_location=x.device))
            rows=[]
            packets=[]
            for j in (0,2):
                zs,_=fit(x,torch.stack(a[j:j+2]),params[0],cfg['settings'])
                for z in zs[40]:
                    payload,row=pack(x,z,cfg['probes'],params)
                    packets.append(payload.cpu().numpy())
                    rows.append(row)
            with data.with_suffix('.part').open('wb') as w:
                np.save(w,np.stack(packets),allow_pickle=False)
            data.with_suffix('.part').replace(data)
            del packets,z,zs,a,payload
            inputs=np.load(data,allow_pickle=False)
            for j,(row,r) in enumerate(zip(rows,group,strict=True)):
                blob=torch.from_numpy(inputs[j]).to(x.device)
                assert run.tensor_id(blob)==row['packet']
                y,offset=restore(blob)
                assert offset.tolist()==row['offset']
                questions=cfg['bank'] if i<8 else r['stems']
                row.update(path=r['path'],logits=score(x,y,questions,params).tolist())
            save_gz(dict(id=i,stamp=stamp,file=sha(data),rows=rows),f)
        rec=json.loads(gzip.decompress(f.read_bytes()))
        assert rec['stamp']==stamp and rec['id']==i and sha(data)==rec['file']
        files[f.name]=sha(f)
        print(m,'anchors',len(files),round(time.monotonic()-start,1),flush=True)
    assert len(files)==20 and plan==job(m)
    save(root/'complete.json',dict(job=plan,files=files,stamp=stamp,seconds=time.monotonic()-start,
                gpu=torch.cuda.get_device_name(),peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':
    main(sys.argv[1])
