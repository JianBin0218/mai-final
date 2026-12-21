"""Score actual Qwen byte records in order. No labels, calibration data or waveform access."""
from worker import A,C,check_guard,load_model
check_guard()
from pathlib import Path
import json
import hashlib
import sys
import time
import torch
from archive_worker import blocked
from design import read,sha
from reader import checkpoints,write_states,prefix,run
from acoustic import state
from memory import unpack
import adaptive
import rank_stop


@torch.no_grad()
def main(model,name):
    assert model=='qwen' and name.isidentifier() and name.startswith('request_')
    spool=C/'requests'
    task=read(spool/(name+'.json'))
    assert set(task)=={'settings','inputs','once'}
    if task['once']:assert len(task['inputs'])==32
    cfg=task['settings']
    x=load_model(model)
    x.audio=x.prefix=blocked
    if cfg['codec']=='adaptive':
        space=adaptive.coordinates(x)
    else:
        assert cfg['codec']=='frame'
        assert sha(A/model/'frame_pca.npz')==read(A/model/'frame_pca.json')['sha']
        bank=state(model,x.device)
    params=checkpoints(model,[cfg['seed']],device=x.device)
    layout=int(cfg['yes_option']=='B')
    q=cfg['question']
    prompt=q+run.SUFFIX[layout]
    for v in (None,q,prompt):x.template(v)
    out=[]
    torch.cuda.synchronize()
    start=time.perf_counter()
    for item in task['inputs']:
        path=Path(item['record'])
        raw=path.read_bytes()
        h=hashlib.sha256(raw).hexdigest()
        assert h==item['sha256'] and len(raw)==32768 and item['codec']==cfg['codec']
        if cfg['codec']=='adaptive':
            a=torch.from_numpy(adaptive.decode(raw,space)).to(device=x.device,dtype=x.dtype)
        else:
            v=torch.frombuffer(bytearray(raw),dtype=torch.uint8).to(x.device)
            a=unpack(v,bank)
        assert a.shape==(item['frames'],4096) and a.isfinite().all()
        states=write_states(x,prefix(x,a),[q],params)[0,0]
        y=x.read([states],[prompt])[0]
        assert y.shape==(2,) and y.isfinite().all()
        ab=y.tolist()
        out.append(dict(sha256=h,raw_AB_logits=ab,yes_margin=ab[layout]-ab[1-layout]))
        if task['once'] and rank_stop.decide(out[0]['yes_margin'],[r['yes_margin'] for r in out[1:]]):
            break
    torch.cuda.synchronize()
    elapsed=1000*(time.perf_counter()-start)
    with (spool/(name+'.result')).open('x') as f:
        json.dump(dict(elapsed_ms=elapsed,settings=cfg,rows=out),f,allow_nan=False)


if __name__=='__main__':main(*sys.argv[1:])
