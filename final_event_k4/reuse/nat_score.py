"""Encode, feature-only read, or at-budget waveform read for the same set of 198 human cases."""
from worker import A,check_guard,load_model
check_guard()
from pathlib import Path
import json,gzip,os,time,sys
import torch
from nat_protocol import location,job,tag,CODES,PLAN
from train import save_gz,run
from sources import digest
from design import read,sha,save,SEEDS
from reader import checkpoints
from memory import write_record
from acoustic import state
from score import to_lists,forbidden
from crowd_score import writer,direct
from followup_run import restore
from nat_audio import NAME,rows,path,put,SIZES
import adaptive as ad
import packet_opus as opus


def encode(m,key,x,clip,bank,space):
    assert sha(Path(clip['path']))==clip['wave']
    x.audio.cache_clear()
    a=x.audio(clip['path'])
    x.audio.cache_clear()
    assert torch.isfinite(a).all() and a.dtype==torch.bfloat16 and a.size(1)*8==SIZES[m]
    z=a.float().cpu().numpy()
    details={}
    for name in CODES:
        if name=='frame':
            raw=write_record(a,bank).cpu().numpy().tobytes()
            r={}
        else:
            raw=ad.encode(z,space,fixed=name=='uniform')
            info=ad.layout(raw,a.size(1))[0]
            assert info['frames']==len(a)
            r={'rank':info['rank']}
        assert len(raw)==SIZES[m]
        f=path(m,key,name)
        put(f,raw)
        assert sha(f)==digest(raw)
        details[name]=dict(file=sha(f),bytes=len(raw),**r)
    return dict(wave=clip['wave'],features=run.tensor_id(a),frames=len(a),codes=details)


def access(x,a,params,m,own,other):
    assert a.ndim==2 and a.dtype==torch.bfloat16 and a.isfinite().all()
    def ask(q):
        scores=writer(x,a,q,params,False) if m=='qwen' else direct(x,a,q)[None]
        assert scores.isfinite().all() and scores.shape==(6 if m=='qwen' else 1,4,2,2)
        return scores
    return to_lists(dict(own=ask(own),other=ask(other)))


def features(m,key,x,bank,space,spec,params,own,other):
    scores={}
    for name in CODES:
        raw=path(m,key,name).read_bytes()
        assert digest(raw)==spec['codes'][name]['file'] and len(raw)==SIZES[m]
        a=restore(raw,name,x.device,x.dtype,bank,space)
        assert len(a)==spec['frames']
        scores[name]=dict(file=digest(raw),answers=access(x,a,params,m,own,other))
    return dict(codes=scores)


def wave(m,key,x,source,spec,params,own,other):
    raw=path(m,key,'opus').read_bytes()
    assert digest(raw)==spec['file'] and len(raw)==SIZES[m]
    stream,pcm=opus.decoded(raw)
    assert pcm==spec['pcm']
    source.cache_clear()
    a=source(stream)
    source.cache_clear()
    stream.close()
    return dict(codes=dict(opus=dict(file=spec['file'],pcm=pcm,frames=len(a),
                          answers=access(x,a,params,m,own,other))))


@torch.no_grad()
def main(m,stage):
    lock=tag()
    plan=read(PLAN)
    meta=job(m,stage,lock)
    folder=location(m,stage)
    folder.mkdir(exist_ok=True,parents=True)
    clips,swap=rows()
    x=load_model(m)
    if stage!='write':
        source=x.audio if stage=='opus' else None
        params=checkpoints(m,SEEDS,device=x.device) if m=='qwen' else None
        x.audio=x.prefix=forbidden
        if stage=='read':inputs=read(location(m,'write')/'complete.json')['archive']
        else:inputs=read(NAME)['files']
    if stage!='opus':
        bank=state(m,x.device)
        space=ad.coordinates(x)
    gpu=dict(hardware=torch.cuda.get_device_name(),id=os.environ['REUSE_GPU_UUID'],torch=str(torch.__version__))
    files,archive={},{}
    begin=time.monotonic()
    for i,key in enumerate(plan['inputs']):
        f=folder/(key+'.json.gz')
        c=clips[key]
        if not f.is_file():
            if stage=='write':
                result=encode(m,key,x,c,bank,space)
            else:
                a,b=c['stems'],clips[swap[key]]['stems']
                if stage=='read':
                    result=features(m,key,x,bank,space,inputs[key],params,a,b)
                else:
                    result=wave(m,key,x,source,inputs[key]['codes'][m],params,a,b)
                result['other']=swap[key]
            save_gz(dict(job=meta,gpu=gpu,key=key,result=result),f)
        v=json.loads(gzip.decompress(f.read_bytes()))
        assert v['key']==key and v['job']==meta
        if stage=='write':
            archive[key]=v['result']
            for k in CODES:assert sha(path(m,key,k))==archive[key]['codes'][k]['file']
        else:assert v['result']['other']==swap[key]
        files[f.name]=sha(f)
        if (i+1)%25==0 or i==0:print(m,stage,i+1,round(time.monotonic()-begin,1),flush=True)
    assert tag()==lock and len(files)==198
    save(folder/'complete.json',dict(files=files,job=meta,gpu=gpu,archive=archive,
         seconds=time.monotonic()-begin,peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':main(*sys.argv[1:])
