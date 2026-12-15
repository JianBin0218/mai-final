"""One-clip question response screen on twelve earlier groups. No stored shared state at read."""
from worker import A,C,D,check_guard,load_model
check_guard()
import gzip,json,sys,time
import torch
from train import save_gz
from design import read,sha,save
from reader import checkpoints,direct,ask
from response_fit import fit
from response_probes import config
from response_report import verify,check_row


@torch.no_grad()
def write(x,m,a,param,i,j):
    torch.cuda.synchronize()
    begin=time.monotonic()
    packets,meta=fit(x,a,param,config())
    torch.cuda.synchronize()
    meta['seconds']=time.monotonic()-begin
    meta['file']={}
    for k,tensor in packets.items():
        assert tensor.shape==(4,x.m.embed.embedding_dim) and tensor.dtype==torch.bfloat16
        raw=tensor.view(torch.uint8).cpu().numpy().tobytes()
        file=C/'four_inputs'/m/f'{i:02}-{j}-{k}.bf16'
        assert len(raw)==8*x.m.embed.embedding_dim
        if file.exists():assert file.read_bytes()==raw
        else:
            tmp=file.with_suffix('.part')
            tmp.write_bytes(raw)
            tmp.replace(file)
        meta['file'][str(k)]=sha(file)
    return meta


@torch.no_grad()
def readout(x,m,params,i,j,questions):
    answers={}
    for k in config()['keep']:
        raw=(C/'four_inputs'/m/f'{i:02}-{j}-{k}.bf16').read_bytes()
        assert len(raw)==8*x.m.embed.embedding_dim
        z=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(4,-1).to(x.device)
        u=direct(x,z,questions)
        v=ask(x,z,questions,params)
        assert u.isfinite().all() and u.shape==(4,2,2)
        assert v.isfinite().all() and v.shape==(1,4,2,2)
        answers[str(k)]=dict(direct=u.tolist(),rebind=v.tolist())
    return answers


@torch.no_grad()
def main(m):
    assert m in ('qwen','dasheng')
    tag=verify()
    if m=='dasheng':assert read(A/'qwen/trace/response/results.json')['gate']['passed']
    folder=A/m/'trace/response'
    folder.mkdir(exist_ok=True,parents=True)
    (C/'four_inputs'/m).mkdir(exist_ok=True,parents=True)
    previous=C/'features'/m/'dev'
    registry=read(previous/'complete.json')['records']
    job=dict(plan=tag,features=sha(previous/'complete.json'),model=m)
    x=load_model(m)
    params=checkpoints(m,[17])
    paths={}
    start=time.monotonic()
    for i,group in enumerate(read(D/'mixtures.json')['FSD'][:12]):
        file=folder/f'{i:02}.json.gz'
        if not file.exists():
            batch=[]
            for j,item in enumerate(group['clips'][::2]):
                idx=str(i*4+j)
                source=previous/(idx+'.pt')
                assert registry[idx]['path']==item['path'] and registry[idx]['sha256']==sha(source)
                audio=torch.load(source,weights_only=True,map_location=x.device)
                log=write(x,m,audio,params[0],i,j)
                del audio
                log['wave']=item['wave']
                log['read']=readout(x,m,params,i,j,item['stems'])
                batch.append(log)
            obj=dict(job=job,group=i,items=batch)
            check_row(obj,config())
            save_gz(obj,file)
        z=json.loads(gzip.decompress(file.read_bytes()))
        assert z['job']==job and z['group']==i
        check_row(z,config())
        paths[file.name]=sha(file)
        print(m,'earlier group',i+1,'elapsed',round(time.monotonic()-start,1),flush=True)
    assert len(paths)==12 and tag==verify()
    save(folder/'complete.json',dict(job=job,files=paths,device=torch.cuda.get_device_name(),
        seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':main(*sys.argv[1:])
