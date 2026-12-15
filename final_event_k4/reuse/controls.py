"""Read-only secondary conditions as specified in COMPARISONS.md."""
from worker import A,C,D,K,check_guard,load_model
check_guard()
from pathlib import Path
import time,sys,os,json,gzip,hashlib
import numpy as np
import torch
from design import locked,groups,MODELS,SEEDS,sha,save,read
from reader import ask,checkpoints,direct
from score import to_lists,forbidden
from train import run,save_gz
from acoustic import state,decode
import streams,rates


@torch.no_grad()
def main(model,method):
    assert model in MODELS and method in ('rates','opus')
    stamp=locked()
    start=time.perf_counter()
    dest=A/model/('control_'+method)
    dest.mkdir(exist_ok=True)
    x=load_model(model)
    weights=checkpoints(model,SEEDS,device=x.device)
    bank=state(model,x.device)
    records=read(A/model/'encode/complete.json')
    assert records['lock']==stamp
    if method=='rates':
        x.audio=x.prefix=forbidden
        source=A/model/'rates.json'
        meta=read(source)
        assert meta['constructor']==sha(A/'rates.py') and meta['model']==model
    else:
        source=A/'streams.json'
        meta=read(source)
        assert meta['constructor']==sha(A/'streams.py')
    assert meta['lock']==stamp
    job=dict(lock=stamp,model=model,method=method,source=sha(source),
             code=sha(A/'controls.py'),reader=sha(A/'reader.py'))
    files={}
    for key,clips in groups():
        if clips[0]['tag']!='familiar':continue
        path=dest/(key+'.json.gz')
        if not path.exists():
            if method=='rates':
                r=rates.path(model,key)
                assert sha(r)==meta['files'][key]
                with np.load(r,allow_pickle=False) as f:
                    small={i:torch.tensor(f['div'+str(i)],device=x.device) for i in rates.DIVISORS}
                raw=C/'records'/model/(key+'.npz')
                assert sha(raw)==records['records'][raw.name]
                with np.load(raw,allow_pickle=False) as f:
                    pool=torch.tensor(f['pool4'][::2],device=x.device)
            output=[]
            for j,c in enumerate(clips[::2]):
                assert c['timing']=='seq'
                if method=='opus':
                    p=streams.stream_path(model,key,j)
                    pin=meta['manifest'][key][str(j)][model]
                    assert pin['source']==c['wave']
                    streams.verify(p.read_bytes(),pin)
                    x.audio.cache_clear()
                    seq={'opus':x.audio(str(p))}
                    x.audio.cache_clear()
                else:
                    seq={f'div{i}':rates.unpack(z[j],bank,i) for i,z in small.items()}
                    seq['pool4']=decode(pool[j],'pool4',None,1)
                answers={}
                for name,a in seq.items():
                    assert torch.isfinite(a).all() and a.dtype==torch.bfloat16
                    v=dict(rebind=ask(x,a,c['stems'],weights),direct=direct(x,a,c['stems']))
                    answers[name]=dict(frames=len(a),acoustic=run.tensor_id(a),**to_lists(v))
                output.append(dict(source=c['wave'],answers=answers))
            save_gz(dict(job=job,key=key,clips=output),path)
        row=json.loads(gzip.decompress(path.read_bytes()))
        assert row['job']==job and key==row['key']
        assert [v['source'] for v in row['clips']]==[c['wave'] for c in clips[::2]]
        files[path.name]=sha(path)
        if len(files)==1 or len(files)%10==0:
            print(model,method,'groups',len(files),'seconds',round(time.perf_counter()-start,2),flush=True)
    assert len(files)==80 and stamp==locked()
    save(dest/'complete.json',dict(job=job,files=files,device=torch.cuda.get_device_name(),torch=torch.__version__,
        seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20))
if __name__=='__main__':main(*sys.argv[1:])
