"""Encode before receiving prompts. Read fixed streams in new processes."""
from worker import check_guard,load_model
check_guard()
from pathlib import Path
import gzip
import json
import os
import sys
import time
import torch
from train import save_gz,run
from sources import digest
from design import read,sha,save,SEEDS
from reader import checkpoints
from memory import write_record
from acoustic import state
from score import to_lists,forbidden
from crowd_score import writer,direct
from followup_run import restore
from nat_score import access
from field_design import location,job,tag,CODES,PLAN
from field_data import WAVES,rows,path,put,SIZES
import progressive as pc
import adaptive as ad
import packet_opus as opus


def encode(m,k,a,bank,space):
    # Only the encoder output, with no prompts, labels or previous retrieval.
    width=a.size(1)
    assert torch.isfinite(a).all() and a.dtype==torch.bfloat16 and width*8==SIZES[m]
    prior=ad.encode(a.float().cpu().numpy(),space)
    full=pc.permute(prior,width)
    assert pc.original(full,width)==prior
    frame=write_record(a,bank).cpu().numpy().tobytes()
    parts=dict(frame=frame,half=full[:len(full)//2],adaptive=full)
    saved={}
    for name,raw in parts.items():
        assert len(raw)==SIZES[m]//(2 if name=='half' else 1)
        file=path(m,k,name)
        put(file,raw)
        assert sha(file)==digest(raw)
        saved[name]=dict(file=sha(file),bytes=len(raw))
        if name!='frame':
            info=pc.describe(raw,width)
            assert info['frames']==len(a) and info['mode']=='planes'
            saved[name].update(rank=info['rank'])
    return dict(features=run.tensor_id(a),frames=len(a),original=digest(prior),codes=saved)


def write(m,k,x,c,bank,space,weights):
    assert sha(Path(c['path']))==c['wave']
    x.audio.cache_clear()
    a=x.audio(c['path'])
    x.audio.cache_clear()
    archive=encode(m,k,a,bank,space)
    q=c['stems']
    assert all(torch.equal(x.template(s)[0],x.template(None)[0]) for s in q)
    scores=to_lists(dict(matched=writer(x,a,q,weights,True),text=direct(x,None,q),native=direct(x,a,q)))
    archive.update(wave=c['wave'])
    return dict(archive=archive,scores=scores)


def features(m,k,x,bank,space,spec,params,own,other):
    scores={}
    for name in CODES:
        raw=path(m,k,name).read_bytes()
        assert digest(raw)==spec['codes'][name]['file']
        assert len(raw)==spec['codes'][name]['bytes']==SIZES[m]//(2 if name=='half' else 1)
        if name=='frame':
            a=restore(raw,name,x.device,x.dtype,bank,space)
        else:
            a=torch.from_numpy(pc.decode(raw,space)).to(device=x.device,dtype=x.dtype)
        assert len(a)==spec['frames']
        scores[name]=dict(file=digest(raw),answers=access(x,a,params,m,own,other))
    return dict(codes=scores)


def wave(m,k,x,source,spec,params,own,other):
    raw=path(m,k,'opus').read_bytes()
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
    params=checkpoints(m,SEEDS,device=x.device) if m=='qwen' or stage=='write' else None
    if stage!='write':
        source=x.audio if stage=='opus' else None
        x.audio=x.prefix=forbidden
        if stage=='read':inputs=read(location(m,'write')/'complete.json')['archive']
        else:inputs=read(WAVES)['files']
    if stage!='opus':
        bank=state(m,x.device)
        space=ad.coordinates(x)
    gpu=dict(hardware=torch.cuda.get_device_name(),id=os.environ['REUSE_GPU_UUID'],torch=str(torch.__version__))
    files,archive={},{}
    begin=time.monotonic()
    for i,k in enumerate(plan['inputs']):
        f=folder/(k+'.json.gz')
        c=clips[k]
        if not f.is_file():
            if stage=='write':
                result=write(m,k,x,c,bank,space,params)
            else:
                a,b=c['stems'],clips[swap[k]]['stems']
                if stage=='read':
                    result=features(m,k,x,bank,space,inputs[k],params,a,b)
                else:
                    result=wave(m,k,x,source,inputs[k]['codes'][m],params,a,b)
                result['other']=swap[k]
            x.template.cache_clear()
            save_gz(dict(job=meta,gpu=gpu,key=k,result=result),f)
        v=json.loads(gzip.decompress(f.read_bytes()))
        assert v['key']==k and v['job']==meta
        if stage=='write':
            archive[k]=v['result']['archive']
            for name in CODES:assert sha(path(m,k,name))==archive[k]['codes'][name]['file']
        else:assert v['result']['other']==swap[k]
        files[f.name]=sha(f)
        if (i+1)%20==0 or i==0:print(m,stage,i+1,round(time.monotonic()-begin,1),flush=True)
    assert tag()==lock and len(files)==len(clips)
    save(folder/'complete.json',dict(files=files,job=meta,gpu=gpu,archive=archive,
         seconds=time.monotonic()-begin,peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':main(*sys.argv[1:])
