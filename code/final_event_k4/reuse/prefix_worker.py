"""Isolated interactive read of a physically shortened adaptive stream."""
from worker import check_guard, A, C, load_model
check_guard()
import json
import sys
import time
from pathlib import Path
import torch
from reader import checkpoints, prefix, write_states, run
from archive_worker import blocked
from sources import read, sha, digest
from adaptive import coordinates
import progressive as pc


@torch.no_grad()
def main(m,token):
    assert token.isidentifier() and token.startswith('request_')
    spool=C/'requests'
    req=read(spool/(token+'.json'))
    assert req['model']==m and req['action']=='ask' and 'audio' not in req
    assert req['codec']=='progressive' and req['positions']=='full'
    f=Path(req['record'])
    raw=f.read_bytes()
    d=4096 if m=='qwen' else 3584
    assert req['sha256']==digest(raw)
    meta=pc.describe(raw,d)
    mode=req['rule']
    if mode=='policy':mode=read(A/'lock.json')['choices'][m]['method']
    assert mode in ('direct','rebind')
    x=load_model(m)
    x.audio=x.prefix=blocked
    w=checkpoints(m,[req['seed']],device=x.device) if mode=='rebind' else None
    torch.cuda.synchronize()
    start=time.perf_counter()
    space=coordinates(x)
    info=dict(derived_bytes=sum(y.nbytes for y in space) if space is not None else 0,
              preparation_s=time.perf_counter()-start)
    data=pc.decode(raw,space)
    assert data.shape==(meta['frames'],d)
    a=torch.from_numpy(data).to(x.device,dtype=x.dtype)
    assert torch.isfinite(a).all()
    order=int(req['yes_last'])
    items=[]
    for q in req['questions']:
        v=write_states(x,prefix(x,a),[q],w)[0,0] if w else a
        if req['format']=='word':
            from generate import ask_words
            result=ask_words(x,m,[(v,q)])[0]
            items.append(dict(question=q,answer=result['text'],tokens=result['ids'],ended=result['ended']))
        else:
            assert req['format']=='binary'
            scores=x.read([v],[q+run.SUFFIX[order]])[0]
            assert scores.isfinite().all()
            ab=scores.tolist()
            letter=int(ab[1]>ab[0])
            items.append(dict(question=q,answer='yes' if letter==order else 'no',letter='AB'[letter],
                    raw_AB_logits=ab,yes_margin=ab[order]-ab[1-order]))
    if req['format']=='binary':info.update(yes_option='AB'[order],yes_logit_offset=0.)
    assert sha(f)==req['sha256']
    out=dict(model=m,record=str(f),codec='progressive',answers=items,format=req['format'],
        method=mode,seed=req['seed'] if w else None,acoustic_inputs=len(a),sha256=digest(raw),**meta,**info)
    with (spool/(token+'.result')).open('x') as stream:
        json.dump(out,stream,allow_nan=False)


if __name__=='__main__':main(*sys.argv[1:])
