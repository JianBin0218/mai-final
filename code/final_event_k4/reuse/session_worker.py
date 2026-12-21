"""Read a progressive archive without reopening it for later questions."""
from worker import A,C,check_guard,load_model
check_guard()
import json
import os
import sys
from pathlib import Path
import torch
from adaptive import coordinates
from archive_worker import blocked
from byte_session import ByteSession
from progressive import decode,TAGS
from reader import checkpoints,prefix,write_states,run
from sources import read
from suffix import LENGTH


@torch.no_grad()
def main(m,token):
    assert token.isidentifier() and token.startswith('request_')
    spool=C/'requests'
    req=read(spool/(token+'.json'))
    assert req['model']==m and req['action']=='selective' and 'audio' not in req
    path=Path(req['record'])
    size=LENGTH[m]
    assert size==req['file_id'][2]
    method=read(A/'lock.json')['choices'][m]['method']
    assert method==('rebind' if m=='qwen' else 'direct')
    order=int(req['yes_last'])
    x=load_model(m)
    x.audio=x.prefix=blocked
    weights=checkpoints(m,[req['seed']],device=x.device) if method=='rebind' else None
    space=coordinates(x)
    def acoustic(raw):
        if raw[:2]!=TAGS['planes']:raise ValueError('Expected a progressive packet in planes order.')
        a=torch.from_numpy(decode(raw,space)).to(x.device,dtype=x.dtype)
        assert a.ndim==2 and a.shape[1]*8==size and a.isfinite().all()
        return a
    def score(raw,q):
        a=acoustic(raw)
        v=write_states(x,prefix(x,a),[q],weights)[0,0] if weights else a
        return x.read([v],[q+run.SUFFIX[order]])[0].tolist()

    items=[]
    with path.open('rb',buffering=0) as stream:
        def guard():
            st=os.fstat(stream.fileno())
            if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]!=req['file_id']:
                raise RuntimeError('Recording changed during this request.')
        guard()
        session=ByteSession(stream,m,req['cache'])
        for q in req['questions']:
            reply=session.binary(lambda raw:score(raw,q),order)
            items.append(dict(question=q,method=method,**reply))
            guard()
        binary_bytes=stream.tell()
        if req['word']:
            from generate import ask_words
            q=req['word']
            reply=session.word(lambda raw:ask_words(x,m,[(acoustic(raw),q)])[0])
            items.append(dict(question=q,**reply))
            guard()
        count=stream.tell()
        assert count==len(session.raw)==sum(a['bytes_read'] for a in items)
    data=dict(record=str(path),codec='progressive',cache=req['cache'],model=m,yes_option='AB'[order],
              seed=req['seed'] if weights else None,bytes=size,answers=items,
              binary_bytes=binary_bytes,bytes_read=count,evaluations=sum(a['evaluations'] for a in items))
    with (spool/(token+'.result')).open('x') as stream:
        json.dump(data,stream,allow_nan=False)


if __name__=='__main__':main(*sys.argv[1:])
