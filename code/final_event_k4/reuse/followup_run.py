"""Confirmation. Waveforms, feature-only reads and playable reads are isolated."""
from worker import A,C,load_model,check_guard
check_guard()
import gzip
import io
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from acoustic import state
from memory import write_record,unpack
from reader import checkpoints,prefix,write_states,all_pairs,direct,ask
from score import forbidden,to_lists
from design import SEEDS,sha,read,save
from train import run,save_gz
from sources import digest
from followup_design import stamp,location,packet,job,groups
from reserve_streams import path as stream,NAME
from adaptive_report import verify_packet
import packet_opus
import adaptive as ad


def new_file(dest,raw):
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.is_file() and dest.read_bytes()==raw:return
    # Only entered before the corresponding group has any published scores.
    tmp=dest.with_suffix('.part')
    tmp.write_bytes(raw)
    tmp.replace(dest)


def prepare(encoder,c):
    assert sha(Path(c['path']))==c['wave']
    encoder.cache_clear()
    a=encoder(c['path'])
    encoder.cache_clear()
    assert a.isfinite().all() and a.dtype==torch.bfloat16
    return a


def write_features(m,methods,key,i,z,bank,space):
    out={}
    a=z.float().cpu().numpy()
    for method in methods:
        if method=='frame':
            raw=write_record(z,bank).cpu().numpy().tobytes()
            y=unpack(torch.from_numpy(np.frombuffer(raw,np.uint8).copy()).to(z.device),bank)
            header=None
        else:
            assert method in ('adaptive','uniform')
            raw=ad.encode(a,space,fixed=method=='uniform')
            y=torch.from_numpy(ad.decode(raw,space)).to(device=z.device,dtype=z.dtype)
            header=ad.layout(raw,z.size(1))[0]
        assert y.shape==z.shape and len(raw)==8*z.size(1)
        verify_packet(raw,m,method)
        f=packet(m,method,key,i)
        new_file(f,raw)
        assert sha(f)==digest(raw)
        b=y.float().cpu().numpy()
        out[method]=dict(sha=digest(raw),bytes=len(raw),energy=float(np.sum(a*a,dtype=np.float64)),
            sq_error=float(np.sum((b-a)**2,dtype=np.float64)),shape=header,
            restored=run.tensor_id(y))
    return out


def student(x,seq,c,params,rule):
    if rule=='rebind':return ask(x,seq,c['stems'],params)
    assert rule=='direct'
    return direct(x,seq,c['stems'])[None]


def write_trial(x,m,key,i,c,params,plan,encoder,bank,space):
    a=prepare(encoder,c)
    assert len(a)==plan['frames']
    saved=write_features(m,plan['features'],key,i,a,bank,space)
    # The acoustic files are already on disk when any question is read.
    q=c['stems']
    z=write_states(x,prefix(x,a),q,params)
    result=dict(matched=all_pairs(x,z,q))
    if m=='dasheng':result['full']=direct(x,a,q)[None]
    return dict(wave=c['wave'],audio=run.tensor_id(a),files=saved,answers=to_lists(result))


def restore(raw,method,device,dtype,bank,space):
    if method=='frame':
        return unpack(torch.from_numpy(np.frombuffer(raw,np.uint8).copy()).to(device),bank)
    return torch.from_numpy(ad.decode(raw,space)).to(device=device,dtype=dtype)


def read_trial(x,m,key,i,c,params,plan,previous,bank,space):
    result={}
    stored={}
    assert previous['wave']==c['wave']
    for method in plan['features']:
        raw=packet(m,method,key,i).read_bytes()
        h=previous['files'][method]
        assert digest(raw)==h['sha'] and len(raw)==h['bytes']==plan['size']
        z=restore(raw,method,x.device,x.dtype,bank,space)
        assert z.shape==(plan['frames'],x.m.embed.embedding_dim) and z.isfinite().all()
        if method=='adaptive' and plan['initial']:
            stems=c['stems']
            latent=write_states(x,prefix(x,z),stems,params)
            grid=all_pairs(x,latent,stems)
            j=torch.arange(4,device=x.device)
            result['initial']=grid
            result[method]=grid[:,j,j]
        else:
            result[method]=student(x,z,c,params,plan['reader'])
        stored[method]=dict(sha=digest(raw),restored=run.tensor_id(z))
    return dict(wave=c['wave'],files=stored,answers=to_lists(result))


def opus_trial(x,m,key,i,c,params,plan,encoder,row):
    ref=row[m]
    raw=stream(m,key,i).read_bytes()
    assert row['wave']==c['wave'] and digest(raw)==ref['packet'] and len(raw)==plan['size']
    buf,pcm=packet_opus.decoded(raw)
    assert type(buf) is io.BytesIO and pcm==ref['pcm']
    encoder.cache_clear()
    a=encoder(buf)
    encoder.cache_clear()
    buf.close()
    assert a.dtype==torch.bfloat16 and a.isfinite().all() and len(a)==plan['frames']
    v=student(x,a,c,params,plan['reader'])
    return dict(wave=c['wave'],packet=ref['packet'],pcm=pcm,acoustic=run.tensor_id(a),
                answers=to_lists(dict(opus=v)))


@torch.no_grad()
def main(m,stage):
    tag=stamp()
    args=job(m,stage,tag)
    cfg=args['config']
    root=location(m,stage)
    root.mkdir(exist_ok=True)
    start=time.monotonic()
    x=load_model(m)
    params=checkpoints(m,SEEDS,device=x.device)
    encoder=x.audio if stage!='read' else None
    x.audio=x.prefix=forbidden
    bank=state(m,x.device) if stage!='opus' else None
    space=ad.coordinates(x) if stage!='opus' and cfg['method']=='adaptive' else None
    previous=read(location(m,'write')/'complete.json') if stage=='read' else None
    streams=read(NAME)['data'] if stage=='opus' else None
    meta=dict(device=torch.cuda.get_device_name(),uuid=os.environ['REUSE_GPU_UUID'],
              torch=str(torch.__version__),gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    out={}
    receipts={}
    for key,clips in groups():
        f=root/(key+'.json.gz')
        if not f.exists():
            if stage=='read':
                # The write receipt contains hashes and byte lengths only.
                # Retrieval never opens the file of previous predictions.
                refs=previous['receipts'][key]
            rows=[]
            for i,c in enumerate(clips):
                # Supply just the permitted fields for each branch.
                c={k:c[k] for k in (('path','wave','stems') if stage=='write' else ('wave','stems'))}
                if stage=='write':
                    item=write_trial(x,m,key,i,c,params,cfg,encoder,bank,space)
                elif stage=='read':
                    item=read_trial(x,m,key,i,c,params,cfg,refs[i],bank,space)
                else:
                    item=opus_trial(x,m,key,i,c,params,cfg,encoder,streams[key][i])
                rows.append(item)
            save_gz(dict(job=args,hardware=meta,key=key,clips=rows),f)
        entry=json.loads(gzip.decompress(f.read_bytes()))
        assert entry['job']==args and entry['key']==key
        assert [r['wave'] for r in entry['clips']]==[c['wave'] for c in clips]
        if stage=='write':
            receipts[key]=[dict(wave=r['wave'],files={k:{p:h[p] for p in ('sha','bytes')}
                              for k,h in r['files'].items()}) for r in entry['clips']]
            for i,r in enumerate(entry['clips']):
                for k,h in r['files'].items():assert sha(packet(m,k,key,i))==h['sha']
        out[f.name]=sha(f)
        if len(out)==1 or not len(out)%16:
            print(m,stage,len(out),key,round(time.monotonic()-start,1),flush=True)
    assert len(out)==192 and stamp()==tag
    save(root/'complete.json',dict(job=args,files=out,hardware=meta,receipts=receipts,
              seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':
    main(*sys.argv[1:])
