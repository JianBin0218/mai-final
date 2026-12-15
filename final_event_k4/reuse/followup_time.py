"""Time the actual standalone recording bytes with old development inputs."""
from worker import A,C,D,check_guard,load_model
check_guard()
from pathlib import Path
import io
import os
import random
import sys
import time
import torch
from acoustic import state
from reader import write_states,checkpoints,prefix
from train import run
from memory import write_record
from sources import digest,read,save,sha
from followup_design import specs,stamp,TIME
from followup_run import restore
from latency import elapsed,as_bytes
import adaptive as ad
import packet_opus


@torch.no_grad()
def main(m):
    tag=stamp()
    cfg=specs()[m]
    steps=list(dict.fromkeys(['frame',cfg['method'],'opus']))
    x=load_model(m)
    bank=state(m,x.device)
    w=checkpoints(m,[17],device=x.device) if cfg['reader']=='rebind' else None
    startup,space=elapsed(lambda:ad.coordinates(x)) if 'adaptive' in steps else (0.,None)
    working=0 if space is None else sum(v.nbytes for v in space)
    rng=random.Random(TIME)
    dev=[c for g in read(D/'mixtures.json')['FSD'][:32] for c in g['clips'][::2]]
    rng.shuffle(dev)
    rows=[]
    begin=time.monotonic()
    for i,c in enumerate(dev[:4]+dev,-4):
        buf=Path(c['path']).read_bytes()
        assert digest(buf)==c['wave']
        stem=c['stems'][(i%4)^2]
        order=(i//4)%2
        text=stem+run.SUFFIX[order]
        for value in (None,stem,text):x.template(value)
        def write(name):
            if name=='opus':
                return packet_opus.pack(packet_opus.mono(io.BytesIO(buf)),cfg['size'])
            z=x.audio(io.BytesIO(buf))
            if name=='frame':
                return as_bytes(write_record(z,bank))
            return ad.encode(z.float().cpu().numpy(),space)
        def query(k):
            if k=='opus':
                blob,_=packet_opus.decoded(raw[k])
                v=x.audio(blob)
                blob.close()
            else:
                v=restore(raw[k],k,x.device,x.dtype,bank,space)
            if w:v=write_states(x,prefix(x,v),[stem],w)[0,0]
            return x.read([v],[text])[0]
        write_order,read_order=steps[:],steps[:]
        rng.shuffle(write_order)
        rng.shuffle(read_order)
        raw,writing,reading,answers={},{},{},{}
        for k in write_order:
            x.audio.cache_clear()
            writing[k],raw[k]=elapsed(lambda:write(k))
            x.audio.cache_clear()
            assert len(raw[k])==cfg['size']
        for k in read_order:
            x.audio.cache_clear()
            reading[k],v=elapsed(lambda:query(k))
            x.audio.cache_clear()
            assert v.shape==(2,) and v.isfinite().all()
            answers[k]=v.tolist()
        if i>=0:
            rows.append(dict(wave=c['wave'],stem=stem,layout=order,order=[write_order,read_order],
                packets={k:digest(v) for k,v in raw.items()},read=reading,write=writing,answers=answers))
        if i>=0 and len(rows)%32==0:print(m,len(rows),round(time.monotonic()-begin,1),flush=True)
    assert len(rows)==128 and tag==stamp()
    save(A/m/'followup_time.json',dict(plan=tag,model=m,settings=cfg,seed=TIME,writer=17,warmup=4,
        study=steps,hardware=torch.cuda.get_device_name(),gpu=os.environ['REUSE_GPU_UUID'],
        derived_bytes=working,init_ms=startup,rows=rows))


if __name__=='__main__':
    main(*sys.argv[1:])
