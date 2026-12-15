"""Frozen short-answer generation with separated ingestion, feature and waveform processes."""
from worker import A,check_guard,load_model
check_guard()
# Load this study before the language-model libraries add namesakes to sys.path.
import analyze
from pathlib import Path
import gzip
import json
import os
import sys
import time
import torch
from train import save_gz,run
from reader import checkpoints
from acoustic import state
from memory import write_record
from score import forbidden
from open_score import writer_states
from generate import ask_words,interface
from design import read,sha,save,SEEDS
from sources import digest
from reply_data import cohorts,path,waves,SIZES,put
from reply_design import tag,job,folder,cases
from followup_run import restore
import nat_protocol
import field_design
import adaptive as ad
import progressive as pc
import packet_opus as opus


def encode(m,k,a,space,bank):
    """No prompts, answers or label-dependent state are used by the archive builder."""
    assert k[0]=='w' and a.dtype==torch.bfloat16 and a.ndim==2 and torch.isfinite(a).all()
    orig=ad.encode(a.float().cpu().numpy(),space)
    meta=pc.permute(orig,a.size(1))
    assert pc.original(meta,a.size(1))==orig
    item={}
    for code,raw in [('adaptive',meta),('frame',write_record(a,bank).cpu().numpy().tobytes())]:
        assert len(raw)==SIZES[m]
        output=path(m,k,code)
        put(output,raw)
        item[code]=dict(file=digest(raw),bytes=len(raw))
    return dict(features=run.tensor_id(a),frames=len(a),original=digest(orig),codes=item)


def baseline(m,k,x,c,bank,space,params,stored):
    assert sha(Path(c['path']))==c['wave']
    x.audio.cache_clear()
    a=x.audio(c['path'])
    x.audio.cache_clear()
    if k.startswith('f'):
        archive=stored[k]
        assert archive['features']==run.tensor_id(a) and archive['wave']==c['wave']
    else:
        archive=encode(m,k,a,space,bank)
        archive['wave']=c['wave']
    for code in ('adaptive','frame'):
        assert sha(path(m,k,code))==archive['codes'][code]['file']
    first,q=c['stems'],c['prompts']
    assert len(first)==4 and len(q)==2
    assert all(torch.equal(x.template(s)[0],x.template(None)[0]) for s in first)
    full=ask_words(x,m,[(a,t) for t in q],chunk=2)
    text=ask_words(x,m,[(None,t) for t in q])
    w=writer_states(x,a,first,params)
    assert w.shape[:3]==(len(SEEDS),4,4)
    matched=ask_words(x,m,[(v,t) for seed in w for v in seed for t in q])
    return dict(archive=archive,outputs=dict(matched=matched,text=text,full=full))


def reuse(m,k,x,c,bank,space,stored,other):
    out,hashes={},{}
    for source,prefix in ((k,''),(other,'swap_')):
        info=stored[source]
        for code in ('frame','adaptive'):
            raw=path(m,source,code).read_bytes()
            assert digest(raw)==info['codes'][code]['file'] and len(raw)==SIZES[m]
            if code=='adaptive' and source[0]!='c':
                a=torch.from_numpy(pc.decode(raw,space)).to(device=x.device,dtype=x.dtype)
            else:
                a=restore(raw,code,x.device,x.dtype,bank,space)
            assert len(a)==info['frames'] and torch.isfinite(a).all()
            out[prefix+code]=ask_words(x,m,[(a,t) for t in c['prompts']],chunk=2)
            hashes[prefix+code]=digest(raw)
    return dict(outputs=out,other=other,hashes=hashes)


def wave(m,k,x,c,encoder,spec):
    raw=path(m,k,'opus').read_bytes()
    assert len(raw)==SIZES[m] and digest(raw)==spec['file']
    stream,pcm=opus.decoded(raw)
    assert pcm==spec['pcm']
    encoder.cache_clear()
    with stream:a=encoder(stream)
    encoder.cache_clear()
    responses=ask_words(x,m,[(a,t) for t in c['prompts']],chunk=2)
    return dict(outputs=dict(opus=responses),file=digest(raw),pcm=pcm)


@torch.no_grad()
def main(m,stage):
    lock=tag()
    meta=job(m,stage,lock)
    dest=folder(m,stage)
    dest.mkdir(exist_ok=True,parents=True)
    keys=cases(stage)
    clips,swap=cohorts()
    x=load_model(m)
    device=dict(hardware=torch.cuda.get_device_name(),id=os.environ['REUSE_GPU_UUID'],torch=str(torch.__version__))
    assert device==meta['device']
    if stage!='write':
        encoder=x.audio if stage=='opus' else None
        x.audio=x.prefix=forbidden
    if stage!='opus':
        bank=state(m,x.device)
        space=ad.coordinates(x)
    if stage=='write':
        params=checkpoints(m,SEEDS,device=x.device)
        stored=read(field_design.location(m,'write')/'complete.json')['archive']
    elif stage=='read':
        stored=read(folder(m,'write')/'complete.json')['archive']
        stored.update(read(nat_protocol.location(m,'write')/'complete.json')['archive'])
        assert set(stored)==set(keys)
    else:streams=waves()
    _,eos,pad=interface(x,m)
    start=time.monotonic()
    files,archive={},{}
    for i,k in enumerate(keys):
        f=dest/(k+'.json.gz')
        if not f.is_file():
            if stage=='write':r=baseline(m,k,x,clips[k],bank,space,params,stored)
            elif stage=='read':r=reuse(m,k,x,clips[k],bank,space,stored,swap[k])
            else:r=wave(m,k,x,clips[k],encoder,streams[k]['codes'][m])
            x.template.cache_clear()
            save_gz(dict(job=meta,key=k,result=r),f)
        record=json.loads(gzip.decompress(f.read_bytes()))
        assert record['job']==meta and record['key']==k
        if stage=='write':
            item=archive[k]=record['result']['archive']
            assert item['wave']==clips[k]['wave']
            for code in ('frame','adaptive'):
                assert sha(path(m,k,code))==item['codes'][code]['file']
        files[f.name]=sha(f)
        if (i+1)%25==0 or i==0:print(m,stage,i+1,round(time.monotonic()-start,1),flush=True)
    assert len(files)==len(keys) and tag()==lock
    save(dest/'complete.json',dict(job=meta,eos=eos,pad=pad,files=files,archive=archive,
           seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':main(*sys.argv[1:])
