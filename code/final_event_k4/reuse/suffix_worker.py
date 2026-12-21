"""Load the model once, then fetch at most two disjoint blocks per binary request."""
from worker import check_guard,A,C,load_model
check_guard()
import json
import os
from pathlib import Path
import sys
import torch
from adaptive import coordinates
from archive_worker import blocked
from progressive import decode,TAGS
from reader import checkpoints,prefix,write_states,run
from sources import read
from suffix import cutoff,serve,LENGTH


@torch.no_grad()
def main(m,token):
    assert token.isidentifier() and token.startswith('request_')
    spool=C/'requests'
    req=read(spool/(token+'.json'))
    assert req['model']==m and req['action']=='selective' and 'audio' not in req
    path=Path(req['record'])
    def verify(stream):
        st=os.fstat(stream.fileno())
        if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]!=req['file_id']:
            raise RuntimeError('Recording changed during this request.')
    size=LENGTH[m]
    assert size==req['file_id'][2]
    method=read(A/'lock.json')['choices'][m]['method']
    assert method==('rebind' if m=='qwen' else 'direct')
    threshold=cutoff(m)
    order=int(req['yes_last'])
    x=load_model(m)
    x.audio=x.prefix=blocked
    weights=checkpoints(m,[req['seed']],device=x.device) if method=='rebind' else None
    space=coordinates(x)
    items=[]
    for q in req['questions']:
        def score(raw):
            if raw[:2]!=TAGS['planes']:raise ValueError('Expected a progressive packet in planes order.')
            a=torch.from_numpy(decode(raw,space)).to(x.device,dtype=x.dtype)
            assert a.ndim==2 and a.shape[1]*8==size and a.isfinite().all()
            v=write_states(x,prefix(x,a),[q],weights)[0,0] if weights else a
            return x.read([v],[q+run.SUFFIX[order]])[0].tolist()
        with path.open('rb',buffering=0) as stream:
            verify(stream)
            reply=serve(stream,score,size,threshold,order)
            assert stream.tell()==reply['bytes_read']
            verify(stream)
        items.append(dict(question=q,answer=reply['result']['answer'],**reply))
    data=dict(record=str(path),codec='progressive',method=method,model=m,yes_option='AB'[order],
              seed=req['seed'] if weights else None,bytes=size,answers=items)
    with (spool/(token+'.result')).open('x') as stream:
        json.dump(data,stream,allow_nan=False)


if __name__=='__main__':main(*sys.argv[1:])
