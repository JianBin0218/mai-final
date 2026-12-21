"""Training and old-development data only. Images of four positions under a fixed transform."""
from worker import A,C,D,check_guard,load_model
check_guard()
import torch,numpy as np
import sys,os,time
from reader import checkpoints
from train import run
from sources import sha,read,save
from slot_transform import write,VARIANTS
from slot_codec import flatten


@torch.no_grad()
def main(m,method):
    assert method in VARIANTS
    x=load_model(m)
    w=checkpoints(m,[17],device=x.device)[0]
    start=time.perf_counter()
    pins={f:sha(A/f) for f in ('slot_extract.py','slot_transform.py','slots.py','slot_codec.py')}
    for name,n in (('train',192),('dev',128)):
        root=C/'features'/m/name
        dest=C/'short'/m/method/name
        dest.mkdir(parents=True,exist_ok=True)
        entries=read(root/'complete.json')['records']
        assert len(entries)==n
        files={}
        for i in range(n):
            key=str(i)
            src=root/(key+'.pt')
            assert sha(src)==entries[key]['sha256']
            a=torch.load(src,map_location=x.device,weights_only=True)
            z=write(x,a,w,method)
            data=flatten(z).cpu().numpy().astype('<f4')
            f=dest/(key+'.npy')
            with f.with_suffix('.part').open('wb') as fd:np.save(fd,data,allow_pickle=False)
            f.with_suffix('.part').replace(f)
            files[key]=dict(path=entries[key]['path'],wave=entries[key]['wave'],length=len(a),sha=sha(f))
            if i==0 or (i+1)%32==0:print(m,method,name,i+1,data.shape,round(time.perf_counter()-start,1),flush=True)
        info=dict(model=m,method=method,stage=name,sources=sha(root/'complete.json'),features=files,programs=pins,
                  width=x.m.embed.embedding_dim,layers=len(z),heads=z.size(2),dimensions=z.size(-1))
        save(dest/'complete.json',info)
        output=A/m/'short'/method
        output.mkdir(exist_ok=True,parents=True)
        save(output/(name+'.json'),info)
if __name__=='__main__':main(*sys.argv[1:])
