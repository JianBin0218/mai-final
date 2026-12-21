"""Collect offsets on 31 earlier reference files, with no target scores."""
from worker import A,C,check_guard,load_model
check_guard()
from pathlib import Path
import gzip
import json
import os
import sys
import time
import numpy as np
import torch
from acoustic import state
from memory import write_record,unpack
from reader import checkpoints,prefix,write_states,current
from score import forbidden,to_lists
from design import SEEDS,sha,save,read
from train import save_gz,run
from sources import digest
from background import PLAN,N,BYTES,packet,folder,job,roster
from adaptive_report import verify_packet
import packet_opus
import adaptive as ad


def materials(stage,i,src,a,methods,bank,space):
    files={}
    if stage=='dev':
        # Make each persistent record with no access to the list of questions.
        assert sha(Path(src['path']))==src['wave']
        v=write_record(a,bank)
        records=dict(frame=v.cpu().numpy().tobytes(),adaptive=ad.encode(a.float().cpu().numpy(),space),
                     opus=packet_opus.pack(packet_opus.mono(src['path']),BYTES))
        for name,data in records.items():
            p=packet(name,i)
            p.parent.mkdir(exist_ok=True,parents=True)
            if not p.exists() or p.read_bytes()!=data:
                part=p.with_suffix('.part')
                part.write_bytes(data)
                part.replace(p)
            assert sha(p)==digest(data)
    else:
        path=folder('dev')/f'{i:02}.json.gz'
        assert sha(path)==read(folder('dev')/'complete.json')['files'][path.name]
        old=json.loads(gzip.decompress(path.read_bytes()))
        assert old['index']==i and old['source']==src
    for k in methods:
        if k=='rewrite':continue
        raw=packet(k,i).read_bytes()
        verify_packet(raw,'qwen',k)
        files[k]=dict(sha=digest(raw),bytes=len(raw))
        if stage!='dev':assert files[k]==old['files'][k]
    return files


def reconstruct(k,raw,x,bank,space,encoder):
    if k=='opus':
        stream,_=packet_opus.decoded(raw)
        encoder.cache_clear()
        z=encoder(stream)
        encoder.cache_clear()
        stream.close()
        return z
    if k=='adaptive':
        return torch.from_numpy(ad.decode(raw,space)).to(device=x.device,dtype=x.dtype)
    assert k=='frame'
    return unpack(torch.from_numpy(np.frombuffer(raw,np.uint8).copy()).to(x.device),bank)


def reads(x,frames,q,w):
    assert frames.shape==(256,4096) and frames.dtype==torch.bfloat16 and frames.isfinite().all()
    cache=prefix(x,frames)
    info=[]
    for start in range(0,len(q),4):
        stems=q[start:start+4]
        tokens=write_states(x,cache,stems,w)
        result=current(x,tokens,stems)
        assert result.shape==(6,len(stems),2,2)
        info.append(result)
    return torch.cat(info,1)


@torch.no_grad()
def main(m,stage):
    assert m=='qwen'
    plan=job(stage)
    assert sha(packet_opus.LIB.parents[2]/'opus-1.6.1.tar.gz')==read(PLAN)['lib']
    base=folder(stage)
    base.mkdir(exist_ok=True)
    features=C/'features/qwen/dev'
    previous=read(features/'complete.json')['records']
    start=time.monotonic()
    x=load_model('qwen')
    encoder=x.audio
    x.audio=x.prefix=forbidden
    bank=state('qwen',x.device)
    space=ad.coordinates(x) if 'adaptive' in plan['methods'] else None
    writers=checkpoints(m,SEEDS,device=x.device)
    hardware=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  uuid=os.environ['REUSE_GPU_UUID'])
    files={}
    for i,src in enumerate(roster()[0]):
        dest=base/f'{i:02}.json.gz'
        if not dest.exists():
            index=str(src['index'])
            path=features/(index+'.pt')
            h=sha(path)
            assert h==previous[index]['sha256'] and previous[index]['wave']==src['wave']
            a=torch.load(path,map_location=x.device,weights_only=True)
            record=materials(stage,i,src,a,plan['methods'],bank,space)
            answers={}
            for k in plan['methods']:
                if k=='rewrite':
                    z=a
                else:
                    raw=packet(k,i).read_bytes()
                    assert digest(raw)==record[k]['sha']
                    z=reconstruct(k,raw,x,bank,space,encoder)
                answers[k]=reads(x,z,plan['questions'],writers)
            save_gz(dict(job=plan,source=src,index=i,files=record,feature=h,hardware=hardware,
                         scores=to_lists(answers)),dest)
        item=json.loads(gzip.decompress(dest.read_bytes()))
        assert item['job']==plan and item['index']==i and item['source']==src
        for k,h in item['files'].items():assert sha(packet(k,i))==h['sha']
        files[dest.name]=sha(dest)
        if not i%5:print(stage,len(files),'references',round(time.monotonic()-start,1),flush=True)
    assert job(stage)==plan and len(files)==N
    save(base/'complete.json',dict(files=files,job=plan,hardware=hardware,seconds=time.monotonic()-start,
             peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':main(*sys.argv[1:])
