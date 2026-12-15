"""Generate diagonal predictions for the rate selector on old examples only."""
from worker import A,C,D,check_guard,load_model
check_guard()
import gzip,sys,json,time
import numpy as np
import torch
from design import locked,read,sha,save,SEEDS
from train import save_gz
from reader import direct,ask,checkpoints
from acoustic import state
from memory import write_record,unpack
from rates import DIVISORS,shrink,unpack as unpack_small


@torch.no_grad()
def main(model):
    stamp=locked()
    x=load_model(model)
    weights=checkpoints(model,SEEDS,device=x.device)
    bank=state(model,x.device)
    width=len(bank['center'])
    src=C/'features'/model/'dev'
    records=read(src/'complete.json')['records']
    assert len(records)==128
    base=A/model/'budget_dev'
    base.mkdir(exist_ok=True)
    job=dict(model=model,lock=stamp,features=sha(src/'complete.json'),seeds=list(SEEDS),
             code={p:sha(A/p) for p in ('budget_dev.py','rates.py','reader.py','memory.py')},
             study=sha(A/'RETENTION.md'))
    files={}
    start=time.perf_counter()
    for i,g in enumerate(read(D/'mixtures.json')['FSD'][:32]):
        f=base/f'{i:02}.json.gz'
        if not f.exists():
            rows=[]
            for j,clip in enumerate(g['clips'][::2]):
                index=str(i*4+j)
                p=src/(index+'.pt')
                assert records[index]['path']==clip['path'] and sha(p)==records[index]['sha256']
                a=torch.load(p,map_location=x.device,weights_only=True)
                packet=write_record(a,bank)
                raw=packet.cpu().numpy()
                qs=clip['stems']
                out={}
                for d in (1,*DIVISORS):
                    if d==1:
                        rec=packet
                        z=unpack(rec,bank)
                    else:
                        rec=torch.from_numpy(shrink(raw,width,d)).to(x.device)
                        z=unpack_small(rec,bank,d)
                    assert rec.numel()*d==width*8 and z.shape==a.shape
                    assert z.isfinite().all()
                    for method,values in [('direct',direct(x,z,qs)),('rebind',ask(x,z,qs,weights))]:
                        assert values.isfinite().all()
                        out[method+'_'+str(d)]=values.tolist()
                rows.append(out)
            save_gz(dict(group=i,job=job,clips=rows),f)
        record=json.loads(gzip.decompress(f.read_bytes()))
        assert record['group']==i and record['job']==job and len(record['clips'])==4
        files[f.name]=sha(f)
        if i==0 or (i+1)%4==0:
            print(model,i+1,'elapsed',round(time.perf_counter()-start,1),flush=True)
    save(base/'complete.json',dict(job=job,files=files,seconds=time.perf_counter()-start,
         peak_mib=torch.cuda.max_memory_allocated()//2**20,device=torch.cuda.get_device_name(),torch=torch.__version__))


if __name__=='__main__':main(sys.argv[1])
