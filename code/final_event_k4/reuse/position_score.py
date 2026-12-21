"""Score one fixed read rule using fewer input embeddings, from archived bytes."""
from worker import A,C,D,check_guard,load_model
check_guard()
import gzip,hashlib,os,sys,json,time
import numpy as np
import torch
from position_design import stamp,tests
from design import SEEDS,groups,sha,read,save
from positions import SIZES,candidates
from position_decoder import unpack_coefficients,summarize,read as query
from train import save_gz
from reader import checkpoints
from acoustic import state
from memory import write_record
from score import forbidden


def clips(m,stage,bank,device):
    if stage=='dev':
        root=C/'features'/m/'dev'
        data=read(root/'complete.json')['records']
        for i,g in enumerate(read(D/'mixtures.json')['FSD'][:32]):
            packets=[]
            for j,c in enumerate(g['clips'][::2]):
                k=str(i*4+j)
                file=root/(k+'.pt')
                assert sha(file)==data[k]['sha256'] and data[k]['wave']==c['wave']
                a=torch.load(file,map_location=device,weights_only=True)
                packets.append(write_record(a,bank).cpu().numpy())
            yield f'{i:02d}',g['clips'][::2],packets
    else:
        root=C/'records'/m
        records=read(A/m/'encode/complete.json')['records']
        for key,group in groups():
            if not key.startswith('familiar-'):continue
            file=root/(key+'.npz')
            assert sha(file)==records[file.name]
            with np.load(file,allow_pickle=False) as z:
                yield key,group[::2],z['q4'][::2].copy()


@torch.no_grad()
def main(m,stage):
    assert stage in ('dev','test')
    sig=stamp()
    q=read(A/'position_plan.json')['models'][m]
    requests=(candidates(q['length'])[:-1] if stage=='dev' else tests(m))
    tag=None if stage=='dev' else sha(A/'position_lock.json')
    base=C/'features'/m/'dev' if stage=='dev' else A/m/'encode'
    job=dict(model=m,stage=stage,plan=sig,packets=sha(base/'complete.json'),choice=tag,
             requests=requests,policy=q['policy'])
    x=load_model(m)
    x.audio=x.prefix=forbidden
    w=checkpoints(m,SEEDS,device=x.device)
    bank=state(m,x.device)
    folder=A/m/('positions_'+stage)
    folder.mkdir(exist_ok=True)
    records={}
    then=time.perf_counter()
    for key,group,packets in clips(m,stage,bank,x.device):
        path=folder/(key+'.json.gz')
        if not path.exists():
            items=[]
            for c,raw in zip(group,packets,strict=True):
                assert c['timing']=='seq'
                v=torch.from_numpy(raw).to(x.device)
                z=unpack_coefficients(v,bank)
                assert len(z)==SIZES[m]
                output={}
                for k,a,edges,timed in summarize(z,bank,requests):
                    logits=query(x,a,c['stems'],w,edges,timed,q['policy'])
                    assert logits.shape==(1 if q['policy']=='direct' else len(SEEDS),4,2,2)
                    assert logits.isfinite().all()
                    output[k]=dict(edges=edges,logits=logits.tolist())
                assert list(output)==requests
                items.append(dict(source=c['wave'],packet=hashlib.sha256(raw.tobytes()).hexdigest(),arms=output))
            save_gz(dict(key=key,job=job,items=items),path)
        row=json.loads(gzip.decompress(path.read_bytes()))
        assert row['job']==job and row['key']==key
        for c,answer,raw in zip(group,row['items'],packets,strict=True):
            assert answer['source']==c['wave'] and answer['packet']==hashlib.sha256(raw.tobytes()).hexdigest()
        records[path.name]=sha(path)
        if len(records)==1 or len(records)%4==0:
            print(m,stage,len(records),'elapsed',round(time.perf_counter()-then,2),'peak',
                  torch.cuda.max_memory_allocated()//2**20,flush=True)
    assert len(records)==(32 if stage=='dev' else 80)
    assert stamp()==sig
    save(folder/'complete.json',dict(job=job,files=records,seconds=time.perf_counter()-then,
        peak_mib=torch.cuda.max_memory_allocated()//2**20,device=torch.cuda.get_device_name(),
        torch=str(torch.__version__)))


if __name__=='__main__':main(*sys.argv[1:])
