"""Single request and end-to-end service costs. No trial labels are used."""
from worker import A,K,C,D,check_guard,load_model
check_guard()
import time,io,os,sys,random,hashlib
from pathlib import Path
import torch,numpy as np
import soundfile as sf
from design import locked,sha,read,save,SEEDS
from train import run
from reader import checkpoints,prefix,write_states
from memory import write_record,unpack
from acoustic import state
import streams

WARMUP=4
RNG=2026121420


def as_bytes(t):
    return t.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def elapsed(fn):
    torch.cuda.synchronize()
    t0=time.perf_counter_ns()
    value=fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns()-t0)*1.e-6,value


def load_bytes(b,device):
    return torch.frombuffer(bytearray(b),dtype=torch.uint8).to(device)


def probe(x,bank,params,raw,opus,c,i,level,fit_stream,waveform,rng):
    width=len(bank['center'])
    w=c['stems'][i%4]
    q=c['stems'][(i%4)^2]
    order=(i//4)%2
    text=q+run.SUFFIX[order]
    # Warm prompt-only embeddings for every treatment. No acoustic prefix survives a timing boundary.
    for prompt in (None,w,q,text):x.template(prompt)
    def feature(buf):
        x.audio.cache_clear()
        return x.audio(io.BytesIO(buf))
    def write(a,stem):
        return write_states(x,prefix(x,a),[stem],params)[0,0]
    def answer(z):
        return x.read([z],[text])[0]
    def ingest_matched():
        return as_bytes(write(feature(raw),w).bfloat16())
    def ingest_q4():
        return as_bytes(write_record(feature(raw),bank))
    def ingest_opus():
        return fit_stream(waveform(io.BytesIO(raw)),8*width)[0]
    def encode_once():
        # An optimistic CPU time with a free oracle giving the fitted rate and level.
        from scipy.signal import resample_poly
        buf=io.BytesIO()
        signal=waveform(io.BytesIO(raw))
        sr,compression=level
        if sr==8000:signal=resample_poly(signal,1,2)
        sf.write(buf,signal,sr,format='OGG',subtype='OPUS',compression_level=compression)
        return buf.getvalue()
    times={}
    cached={}
    def run_one(name,fn):
        x.audio.cache_clear()
        times[name],result=elapsed(fn)
        x.audio.cache_clear()
        return result
    process=[('matched',ingest_matched),('q4',ingest_q4),('opus',ingest_opus),('opus_oracle_level',encode_once)]
    rng.shuffle(process)
    for method,fn in process:
        cached[method]=run_one('ingest_'+method,fn)
    assert len(cached['q4'])==len(cached['matched'])==8*width
    assert len(cached['opus'])==len(cached['opus_oracle_level'])==len(opus)
    decoded=streams.decoded(opus)[0]
    for nm in ('opus','opus_oracle_level'):
        assert np.array_equal(streams.decoded(cached[nm])[0],decoded)
    def q4():
        return unpack(load_bytes(cached['q4'],x.device),bank)
    def matched():
        m=load_bytes(cached['matched'],x.device).view(torch.bfloat16).view(4,width)
        return answer(m)
    def rebind(a):
        return answer(write(a,q))
    methods=[('matched',matched),
             ('q4_direct',lambda:answer(q4())),('q4_rebind',lambda:rebind(q4())),
             ('opus_direct',lambda:answer(feature(opus))),('opus_rebind',lambda:rebind(feature(opus))),
             ('raw_direct',lambda:answer(feature(raw))),('raw_rebind',lambda:rebind(feature(raw)))]
    rng.shuffle(methods)
    outputs={}
    for method,fn in methods:
        result=run_one('read_'+method,fn)
        assert torch.isfinite(result).all() and result.shape==(2,)
        outputs[method]=result.tolist()
    lo,hi=cached['q4'][-2:]
    sizes=dict(frames=lo+256*hi,prefix=len(x.template(None)[0]),initial_suffix=len(x.template(w)[1]),
               current_suffix=len(x.template(q)[1]),read_suffix=len(x.template(text)[1]),
               raw=len(raw),opus=len(opus),q4=len(cached['q4']),matched=len(cached['matched']))
    sizes['matched_write_positions']=sizes['prefix']+sizes['frames']+sizes['initial_suffix']+4
    sizes['rebind_write_positions']=sizes['prefix']+sizes['frames']+sizes['current_suffix']+4
    sizes['short_read_positions']=sizes['prefix']+4+sizes['read_suffix']
    sizes['direct_read_positions']=sizes['prefix']+sizes['frames']+sizes['read_suffix']
    return dict(wave=c['wave'],question=q,writer=w,layout=order,service_ms=times,outputs=outputs,sizes=sizes,
                ingest_order=[k for k,_ in process],read_order=[k for k,_ in methods])


@torch.no_grad()
def main(model):
    tag=locked()
    x=load_model(model)
    from baseline import waveform
    sys.path.insert(0,str((K/'wave_cache').resolve()))
    from prepare_codec import fit_stream
    bank=state(model,x.device)
    params=checkpoints(model,SEEDS[:1],device=x.device)
    sources=read(A/'streams.json')
    assert sources['lock']==tag
    rng=random.Random(RNG)
    items=[(g,j,c) for g,j,c in streams.items() if g.startswith('old-')]
    assert len(items)==128
    rng.shuffle(items)
    output=[]
    start=time.perf_counter()
    for i,(g,j,c) in enumerate(items[:WARMUP]+items,-WARMUP):
        p=Path(c['path'])
        assert sha(p)==c['wave']
        raw=p.read_bytes()
        path=streams.stream_path(model,g,j)
        pin=sources['manifest'][g][str(j)][model]
        buf=path.read_bytes()
        streams.verify(buf,pin)
        if i==-WARMUP:
            for file,data in ((p,raw),(path,buf)):
                assert torch.equal(x.audio(str(file)),x.audio(io.BytesIO(data)))
                x.audio.cache_clear()
        v=probe(x,bank,params,raw,buf,c,i,(pin['rate'],pin['level']),fit_stream,waveform,rng)
        if i>=0:
            output.append(dict(key=g,index=j,**v))
        if (i+1)%16==0:print(model,i+1,'latency examples in',round(time.perf_counter()-start,1),'s',flush=True)
    assert len(output)==len(items)
    print('per-request service times in milliseconds')
    for key in sorted(output[0]['service_ms']):
        print(key,np.percentile([r['service_ms'][key] for r in output],[50,95]).round(2))
    assert tag==locked()
    save(A/model/'latency.json',dict(model=model,device=torch.cuda.get_device_name(),torch=torch.__version__,
        seed=SEEDS[0],rng=RNG,warmup=WARMUP,lock=tag,script=sha(A/'latency.py'),streams=sha(A/'streams.json'),
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],seconds=time.perf_counter()-start,measurements=output))
if __name__=='__main__':main(sys.argv[1])
