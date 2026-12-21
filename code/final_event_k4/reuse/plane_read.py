"""Feature-only prefix development pass. Every read opens a separate, possibly short file."""
from worker import check_guard,load_model
check_guard()
import gzip
import json
import sys
import time
import numpy as np
import torch
import adaptive
import progressive
from reader import checkpoints,ask,direct
from score import forbidden,to_lists
from train import save_gz
from plane_pilot import cases,job,inputs,folder,CODES,packet,read,sha,save,SEEDS,WIDTHS,digest


@torch.no_grad()
def main(m):
    profile=job(m)
    info=read(inputs(m))['records']
    root=folder(m)
    root.mkdir(exist_ok=True)
    x=load_model(m)
    x.audio=x.prefix=forbidden
    space=adaptive.coordinates(x)
    params=checkpoints(m,SEEDS) if m=='qwen' else None
    start=time.monotonic()
    files={}
    for key,g in cases():
        path=root/(key+'.json.gz')
        if not path.exists():
            rows=[]
            for i,c in enumerate(g):
                entry=info[key][i]
                assert entry['source']==c['wave']
                scores={}
                hashes={}
                for name in CODES:
                    p=packet(m,key,i,name)
                    data=p.read_bytes()
                    hashes[name]=digest(data)
                    assert hashes[name]==entry['files'][name]['sha']
                    j=int(name[-1]) if name!='adaptive' else 1
                    assert len(data)==8*WIDTHS[m]//j==entry['files'][name]['length']
                    a=progressive.decode(data,space)
                    assert a.shape==((256,4096) if m=='qwen' else (51,3584)) and np.isfinite(a).all()
                    v=torch.from_numpy(a).to(x.device,dtype=x.dtype)
                    q=c['stems']
                    scores[name]=ask(x,v,q,params) if m=='qwen' else direct(x,v,q)[None]
                rows.append(dict(source=c['wave'],hashes=hashes,answers=to_lists(scores)))
            save_gz(dict(job=profile,key=key,clips=rows),path)
        z=json.loads(gzip.decompress(path.read_bytes()))
        assert z['job']==profile and z['key']==key
        assert [a['source'] for a in z['clips']]==[a['wave'] for a in g]
        files[path.name]=sha(path)
        print(m,len(files),round(time.monotonic()-start,2))
    assert len(files)==16 and job(m)==profile
    save(root/'complete.json',dict(job=profile,files=files,seconds=time.monotonic()-start,
        device=torch.cuda.get_device_name(),peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':main(*sys.argv[1:])
