"""Evaluate the registered human questions. Reading is isolated from all waveforms."""
from worker import A,C,D,check_guard,load_model
check_guard()
from pathlib import Path
import os,sys,hashlib,json,gzip,time
import torch
from crowd_design import stamp,packet
from design import read,sha,save,MODELS,SEEDS
from reader import checkpoints,prefix,write_states,prompts,native
from score import forbidden,to_lists
from acoustic import state
from memory import write_record,unpack
from train import save_gz,run

def direct(x,a,stems):
    return native(x,[a]*8,prompts(stems),2 if a is not None else 8).view(4,2,2)


def writer(x,a,stems,weights,cross):
    # Use short seed batches for the longer human recordings.
    kv=prefix(x,a)
    z=torch.cat([write_states(x,kv,stems,weights[i:i+2]) for i in range(0,len(weights),2)])
    del kv
    if cross:
        vals=[q for seed in z for q in seed for _ in range(8)]
        texts=prompts(stems)*(4*len(weights))
        return native(x,vals,texts,24).view(len(weights),4,4,2,2)
    vals=[q for seed in z for q in seed for _ in (0,1)]
    return native(x,vals,prompts(stems)*len(weights),24).view(len(weights),4,2,2)


def write(x,c,m,weights,bank):
    path=Path(c['path'])
    assert sha(path)==c['wave']
    a=x.audio(str(path))
    assert torch.isfinite(a).all() and a.dtype==torch.bfloat16
    record=write_record(a,bank)
    dest=packet(m,c['key'])
    tmp=dest.with_suffix('.part')
    tmp.write_bytes(record.cpu().numpy().tobytes())
    tmp.replace(dest)
    assert dest.stat().st_size==8*a.size(1)
    q=c['stems']
    assert all(torch.equal(x.template(s)[0],x.template(None)[0]) for s in q)
    scores=to_lists(dict(matched=writer(x,a,q,weights,True),text=direct(x,None,q),full=direct(x,a,q)))
    x.audio.cache_clear()
    return dict(frames=len(a),features=run.tensor_id(a),wave=c['wave'],scores=scores)


def load(x,bank,m,key,pins):
    path=packet(m,key)
    assert sha(path)==pins[key]
    raw=torch.frombuffer(bytearray(path.read_bytes()),dtype=torch.uint8).to(x.device)
    a=unpack(raw,bank)
    assert torch.isfinite(a).all()
    return a


def evaluate(x,m,key,q,other,weights,bank,pins):
    a=load(x,bank,m,key,pins)
    z=dict(cross=writer(x,a,q,weights,True),direct=direct(x,a,q))
    if other:
        swap=load(x,bank,m,other,pins)
        z['swap_rebind']=writer(x,swap,q,weights,False)
        z['swap_direct']=direct(x,swap,q)
    return dict(frames=len(a),other=other,scores=to_lists(z))


@torch.no_grad()
def main(model,stage):
    assert model in MODELS and stage in ('encode','decode')
    begin=time.perf_counter()
    token=stamp()
    root=A/model/('crowd_'+stage)
    root.mkdir(exist_ok=True)
    data=read(A/'crowd.json')
    packet(model,'example').parent.mkdir(parents=True,exist_ok=True)
    x=load_model(model)
    params=checkpoints(model,SEEDS,device=x.device)
    bank=state(model,x.device)
    if stage=='decode':
        info=read(A/model/'crowd_encode/complete.json')
        assert info['stamp']==token
        x.audio=x.prefix=forbidden
    files={}
    archive={}
    # Score the longest recording first to check peak usage at admission.
    for i,c in enumerate(sorted(data['recordings'],key=lambda c:-c['duration'])):
        key=c['key']
        f=root/(key+'.json.gz')
        if not f.exists():
            if stage=='encode':
                row=write(x,c,model,params,bank)
            else:
                row=evaluate(x,model,key,c['stems'],data['swaps'].get(key),params,bank,info['archive'])
            x.template.cache_clear()
            save_gz(dict(stamp=token,model=model,key=key,stage=stage,packet=sha(packet(model,key)),**row),f)
        meta=json.loads(gzip.decompress(f.read_bytes()))
        assert (meta['stamp'],meta['key'],meta['stage'],meta['model'])==(token,key,stage,model)
        assert sha(packet(model,key))==meta['packet']
        if stage=='encode':assert meta['wave']==c['wave']
        else:assert meta['other']==data['swaps'].get(key) and meta['packet']==info['archive'][key]
        files[f.name]=sha(f)
        archive[key]=meta['packet']
        if (i+1)%25==0 or not i:print(model,stage,i+1,'elapsed',round(time.perf_counter()-begin,1),flush=True)
    assert stamp()==token and len(files)==473
    save(root/'complete.json',dict(stamp=token,model=model,stage=stage,files=files,archive=archive,
        seconds=time.perf_counter()-begin,peak_mib=torch.cuda.max_memory_allocated()//2**20,
        torch=torch.__version__,device=torch.cuda.get_device_name()))
if __name__=='__main__':main(*sys.argv[1:])
