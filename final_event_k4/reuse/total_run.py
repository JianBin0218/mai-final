"""Guarded, separate jobs for complete archived rows and for development timing."""
import gzip
import io
import json
import os
from pathlib import Path
import random
import sys
import time
from worker import A,D,check_guard,load_model
check_guard()
import torch
import numpy as np
from design import SEEDS,read,save,sha
from sources import digest
from train import run,save_gz
from acoustic import state
from memory import write_record
from reader import checkpoints,ask,direct,prefix,write_states
from latency import elapsed,load_bytes,as_bytes
from small_time import decoded
from collection import read_header,read_row,restored,digest_file
from total_design import ROOT,N,stamp,packet,spec,cases,span,inspect,RNG
import factor
import rates
import packet_opus


def load_archive(m,x):
    config=spec(m)
    path=ROOT/config['feature']
    assert digest_file(path)==config['sha256']
    with path.open('rb') as f:
        info,shared=read_header(m,f)
    arrays=restored(shared)
    device={k:torch.from_numpy(v).to(x.device) for k,v in arrays.items()}
    return info,device,arrays['rms']


def feature(raw,tag,bank,rms):
    if tag.startswith('factor'):return factor.decoder_inputs(raw,rms,bank)
    return rates.unpack(load_bytes(raw,bank['basis'].device),bank,int(tag.split('_')[-1]))


def environment(m,tag):
    return dict(model=m,plan=tag,torch=str(torch.__version__),hardware=torch.cuda.get_device_name(),
                physical=os.environ['CUDA_VISIBLE_DEVICES'])


@torch.no_grad()
def evaluate(m):
    tag=stamp()
    settings=read(A/'total_files.json')['models'][m]
    cfg=spec(m)
    labels=cases()
    root=A/m/'total_read'
    root.mkdir(exist_ok=True)
    records={}
    x=load_model(m)
    w=checkpoints(m,SEEDS,device=x.device) if cfg['rule']=='rebind' else None
    info,bank,rms=load_archive(m,x)
    wave=(ROOT/cfg['opus']).read_bytes()
    inspect(wave,cfg['bytes'])
    assert digest(wave)==settings['opus_sha256']
    assert info['total_bytes']==len(wave)==cfg['bytes']
    job=dict(model=m,plan=tag,rule=cfg['rule'],codec=cfg['codec'])
    then=time.monotonic()
    encoder=x.audio
    def from_opus(v):
        assert type(v)==io.BytesIO
        encoder.cache_clear()
        a=encoder(v)
        encoder.cache_clear()
        return a
    x.audio=from_opus
    with (ROOT/cfg['feature']).open('rb') as f:
        for g in range(N//4):
            key=f'familiar-{g:02d}'
            p=root/(key+'.json.gz')
            clips=labels[g*4:g*4+4]
            if not p.exists():
                rows=[]
                for j,c in enumerate(clips):
                    idx=g*4+j
                    code,h=read_row(m,f,info,idx)
                    assert h['codec']+'_'+str(h['divisor'])==cfg['codec']
                    raw=packet(wave,idx)
                    expect=settings['rows'][idx]
                    assert digest(raw)==expect['packet'] and expect['wave']==c['wave']
                    file,pcm=packet_opus.decoded(raw)
                    assert pcm==expect['pcm']
                    signals=dict(code=feature(code,cfg['codec'],bank,rms),opus=x.audio(file))
                    file.close()
                    scores={}
                    for name,u in signals.items():
                        assert torch.isfinite(u).all() and u.dtype==torch.bfloat16 and len(u)==h['frames']
                        v=ask(x,u,c['stems'],w) if w else direct(x,u,c['stems'])[None]
                        assert v.shape==(6 if w else 1,4,2,2) and torch.isfinite(v).all()
                        scores[name]=dict(logits=v.tolist(),acoustic=run.tensor_id(u),
                            packet=digest(code if name=='code' else raw),bytes=len(code if name=='code' else raw))
                    rows.append(dict(source=c['wave'],answers=scores))
                save_gz(dict(key=key,job=job,clips=rows),p)
            obj=json.loads(gzip.decompress(p.read_bytes()))
            assert (obj['job'],obj['key'])==(job,key)
            assert [r['source'] for r in obj['clips']]==[c['wave'] for c in clips]
            records[p.name]=sha(p)
            if len(records)==1 or len(records)%10==0:
                print(m,'collection groups',len(records),round(time.monotonic()-then,2),flush=True)
    assert len(records)==80 and stamp()==tag
    save(root/'complete.json',dict(job=job,files=records,meta=environment(m,tag),
         seconds=time.monotonic()-then,peak_mib=torch.cuda.max_memory_allocated()//2**20))


@torch.no_grad()
def times(m):
    tag=stamp()
    cfg=spec(m)
    x=load_model(m)
    bank=state(m,x.device)
    info,read_bank,rms=load_archive(m,x)
    d=info['width']
    codec=cfg['codec']
    assert codec in ('factor_4','frame_8')
    w=checkpoints(m,[17],device=x.device) if cfg['rule']=='rebind' else None
    dev=[c for g in read(D/'mixtures.json')['FSD'][:32] for c in g['clips'][::2]]
    rng=random.Random(RNG)
    rng.shuffle(dev)
    entries=[]
    then=time.monotonic()
    for i,c in enumerate(dev[:4]+dev,-4):
        path=Path(c['path'])
        assert sha(path)==c['wave']
        buf=path.read_bytes()
        stem=c['stems'][(i%4)^2]
        layout=(i//4)%2
        question=stem+run.SUFFIX[layout]
        for s in (None,stem,question):x.template(s)
        start,end=span(cfg['bytes'],max(i,0))
        def code():
            v=write_record(x.audio(io.BytesIO(buf)),bank)
            if codec=='factor_4':
                return factor.convert(as_bytes(v),rms,d,[codec])[codec]
            return rates.shrink(v.cpu().numpy(),d,8).tobytes()
        def opus():
            return packet_opus.pack(packet_opus.mono(io.BytesIO(buf)),end-start)
        def query(name):
            raw=saved[name]
            if name=='code':a=feature(raw,codec,read_bank,rms)
            else:a=x.audio(decoded(raw))
            if w:a=write_states(x,prefix(x,a),[stem],w)[0,0]
            return x.read([a],[question])[0]
        actions=[('code',code),('opus',opus)]
        rng.shuffle(actions)
        saved,write,reading,logits={},{},{},{}
        for key,func in actions:
            x.audio.cache_clear()
            write[key],saved[key]=elapsed(func)
            x.audio.cache_clear()
        assert len(saved['code'])==cfg['record'] and len(saved['opus'])==end-start
        order=['code','opus']
        rng.shuffle(order)
        for key in order:
            x.audio.cache_clear()
            reading[key],s=elapsed(lambda:query(key))
            x.audio.cache_clear()
            assert s.isfinite().all() and s.shape==(2,)
            logits[key]=s.tolist()
        if i>=0:
            entries.append(dict(wave=c['wave'],stem=stem,layout=layout,order=[list(saved),order],
                 sizes={k:len(v) for k,v in saved.items()},packets={k:digest(v) for k,v in saved.items()},
                 write_ms=write,read_ms=reading,logits=logits))
        if len(entries) and len(entries)%32==0:
            print(m,'collection cost',len(entries),round(time.monotonic()-then,1),flush=True)
    assert len(entries)==128 and tag==stamp()
    save(A/m/'total_time.json',dict(**environment(m,tag),order_seed=RNG,writer_seed=17,warmup=4,
          settings=cfg,rows=entries))


if __name__=='__main__':
    {'read':evaluate,'time':times}[sys.argv[2]](sys.argv[1])
