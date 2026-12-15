"""An isolated adaptive write or read. No PCA training file is loaded."""
from worker import A,C,check_guard,load_model
check_guard()
import json
from pathlib import Path
import sys
import time
import torch
from design import read,sha
from reader import checkpoints,prefix,write_states,run
from archive_worker import blocked
import adaptive as ad


def predict(x,m,req,raw,space):
    x.audio=x.prefix=blocked
    mode=req['rule']
    if mode=='policy':
        mode=read(A/'lock.json')['choices'][m]['method']
    assert mode in ('direct','rebind') and req['positions']=='full'
    if mode=='rebind':
        params=checkpoints(m,[req['seed']],device=x.device)
    order=int(req['yes_last'])
    frames=ad.decode(raw,space)
    a=torch.from_numpy(frames).to(device=x.device,dtype=x.dtype)
    assert torch.isfinite(a).all()
    answers=[]
    for q in req['questions']:
        v=write_states(x,prefix(x,a),[q],params)[0,0] if mode=='rebind' else a
        if req['format']=='word':
            from generate import ask_words
            ans=ask_words(x,m,[(v,q)])[0]
            answers.append(dict(question=q,answer=ans['text'],tokens=ans['ids'],ended=ans['ended']))
        else:
            p=x.read([v],[q+run.SUFFIX[order]])[0]
            assert p.isfinite().all()
            ab=p.tolist()
            bit=int(ab[1]>ab[0])
            answers.append(dict(question=q,answer='yes' if bit==order else 'no',
                letter='AB'[bit],raw_AB_logits=ab,yes_margin=ab[order]-ab[1-order]))
    meta=dict(answers=answers,format=req['format'],method=mode,
              seed=req['seed'] if mode=='rebind' else None,acoustic_inputs=len(a))
    if req['format']=='binary':
        meta.update(yes_option='AB'[order],yes_logit_offset=0.)
    return meta


@torch.no_grad()
def main(m,token):
    assert token.startswith('request_') and token.isidentifier()
    spool=C/'requests'
    req=read(spool/(token+'.json'))
    assert req['model']==m and req['codec']=='adaptive'
    path=Path(req['record'])
    x=load_model(m)
    d=x.m.embed.embedding_dim
    assert d==(4096 if m=='qwen' else 3584)
    torch.cuda.synchronize()
    start=time.perf_counter()
    space=ad.coordinates(x)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    doc=dict(preparation_s=elapsed,derived_bytes=0 if space is None else sum(u.nbytes for u in space))
    if req['action']=='write':
        import soundfile as sf
        assert set(req)=={'model','action','record','audio','codec','divisor'}
        if not 0<sf.info(req['audio']).duration<=30:
            raise ValueError('Use one supported audio file of up to 30 seconds.')
        v=x.audio(str(Path(req['audio']).resolve()))
        raw=ad.encode(v.float().cpu().numpy(),space,divisor=req['divisor'])
        assert len(raw)*req['divisor']==8*d
        assert ad.decode(raw,space).shape==tuple(v.shape)
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb') as f:f.write(raw)
    else:
        assert req['action']=='ask' and 'audio' not in req
        assert sha(path)==req['sha256']
        raw=path.read_bytes()
        doc.update(predict(x,m,req,raw,space))
        assert sha(path)==req['sha256']
    meta=ad.layout(raw,d)[0]
    out=dict(model=m,codec='adaptive',record=str(path),sha256=sha(path),
             divisor=8*d//len(raw),**meta,**doc)
    with (spool/(token+'.result')).open('x') as f:
        json.dump(out,f,allow_nan=False)


if __name__=='__main__':main(*sys.argv[1:])
