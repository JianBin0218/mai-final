"""Reader latency for the same three eighth-size budgets on the 128 old clips."""
from worker import A,D,check_guard,load_model
check_guard()
import sys,os,time,io,random,hashlib
import numpy as np
import torch
import soundfile as sf
from pathlib import Path
from design import read,save,sha,SEEDS
from train import run
from acoustic import state
from latency import as_bytes,elapsed,load_bytes
from memory import write_record
from factor_design import stamp,profile
from reader import prefix,write_states,checkpoints
import packet_opus,factor,rates

WARMUP=4
RNG=2026121473


def decoded(buf):
    # Same floating-point interface to the backbone as in compact_score.py.
    # The timed version omits hashing the decoded signal for the audit.
    x=packet_opus.unpack(buf)
    f=io.BytesIO()
    sf.write(f,x,packet_opus.RATE,format='WAV',subtype='FLOAT')
    f.seek(0)
    return f


@torch.no_grad()
def main(m):
    tag=stamp()
    x=load_model(m)
    bank=state(m,x.device)
    d=len(bank['center'])
    rms=bank['rms'].cpu().numpy()
    w=checkpoints(m,SEEDS[:1],device=x.device)
    rule=profile(m)['rule']
    rng=random.Random(RNG)
    cases=[c for g in read(D/'mixtures.json')['FSD'][:32] for c in g['clips'][::2]]
    assert len(cases)==128
    rng.shuffle(cases)
    history=[]
    start=time.monotonic()
    for i,c in enumerate(cases[:WARMUP]+cases,-WARMUP):
        f=Path(c['path'])
        assert sha(f)==c['wave']
        buf=f.read_bytes()
        stem=c['stems'][(i%4)^2]
        layout=(i//4)%2
        prompt=stem+run.SUFFIX[layout]
        for text in (None,stem,prompt):x.template(text)
        def original():
            return as_bytes(write_record(x.audio(io.BytesIO(buf)),bank))
        def frame():
            return rates.shrink(np.frombuffer(original(),dtype=np.uint8),d,8).tobytes()
        def lowrank():
            return factor.convert(original(),rms,d,['factor_8'])['factor_8']
        def waveform():
            return packet_opus.pack(packet_opus.mono(io.BytesIO(buf)),d)
        def ask(name):
            data=saved[name]
            if name=='opus':
                a=x.audio(decoded(data))
            elif name=='frame':
                a=rates.unpack(load_bytes(data,x.device),bank,8)
            else:
                a=factor.decoder_inputs(data,rms,bank)
            if rule=='rebind':a=write_states(x,prefix(x,a),[stem],w)[0,0]
            return x.read([a],[prompt])[0]
        actions=[('frame',frame),('factor',lowrank),('opus',waveform)]
        rng.shuffle(actions)
        saved={}
        ingestion={}
        reading={}
        logits={}
        for key,fn in actions:
            x.audio.cache_clear()
            ingestion[key],saved[key]=elapsed(fn)
            x.audio.cache_clear()
            assert len(saved[key])==d
        chain=list(saved)
        rng.shuffle(chain)
        for key in chain:
            x.audio.cache_clear()
            reading[key],out=elapsed(lambda:ask(key))
            x.audio.cache_clear()
            assert torch.isfinite(out).all() and out.shape==(2,)
            logits[key]=out.tolist()
        if i>=0:
            history.append(dict(wave=c['wave'],q=stem,layout=layout,sizes={k:len(v) for k,v in saved.items()},
               packets={k:hashlib.sha256(v).hexdigest() for k,v in saved.items()},order=[list(saved),chain],
               write_ms=ingestion,read_ms=reading,logits=logits))
        if (i+1)%16==0:print(m,'small service',len(history),round(time.monotonic()-start,1),flush=True)
    assert len(history)==128 and stamp()==tag
    result=dict(model=m,stamp=tag,rule=rule,seed=17,measurements=history,
           hardware=torch.cuda.get_device_name(),version=torch.__version__,card=os.environ['CUDA_VISIBLE_DEVICES'],
           rng=RNG,warmup=WARMUP,code={q:sha(A/q) for q in ('small_time.py','latency.py','packet_opus.py')})
    save(A/m/'small_time.json',result)

if __name__=='__main__':main(sys.argv[1])
