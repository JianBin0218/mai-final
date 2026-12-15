"""One isolated model process, either writing audio or reading an immutable packet."""
from worker import A,C,K,load_model,check_guard
check_guard()
import json,os,sys
from pathlib import Path
import torch
from design import read,sha
from acoustic import state
from capacity import check,selected,reduce_record
from rates import unpack as small
from memory import write_record,unpack
from reader import checkpoints,prefix,write_states,run


def blocked(*args,**kwargs):
    raise RuntimeError('The read operation cannot access a recording or its original prefix.')


@torch.no_grad()
def predict(x,bank,m,job,raw):
    x.audio=x.prefix=blocked
    v=torch.frombuffer(bytearray(raw),dtype=torch.uint8).to(x.device)
    locked=read(A/'lock.json')
    header=check(m,raw)
    div=header['divisor']
    codec=header['codec']
    pos=job['positions']
    if codec!='frame':
        from factor import decoder_inputs
        rms=bank['rms'].cpu().numpy()
    mode=job['rule']
    if mode=='selected':
        mode,size=selected(m)
        assert size==div
    if mode=='policy':mode=locked['choices'][m]['method']
    layout=int(job['yes_last'])
    shift=0.
    if mode=='rebind':
        params=checkpoints(m,[job['seed']],device=x.device)
    if mode=='calibrated':
        shift=read(A/'offsets.json')['models'][m]['direct']['offset'][layout]
    answers=[]
    for question in job['questions']:
        if pos!='full':
            from position_decoder import summarize,unpack_coefficients,rewrite,direct_read
            assert job['format']=='binary' and job['rule']=='policy' and div==1
            _,a,edges,timed=next(summarize(unpack_coefficients(v,bank),bank,[pos]))
            if mode=='rebind':a=rewrite(x,a,[question],params,edges,timed)[0,0]
        else:
            if codec!='frame':a=decoder_inputs(raw,rms,bank)
            else:a=unpack(v,bank) if div==1 else small(v,bank,div)
            if mode=='rebind':a=write_states(x,prefix(x,a),[question],params)[0,0]
        if job['format']=='word':
            from generate import ask_words
            item=ask_words(x,m,[(a,question)])[0]
            answers.append(dict(question=question,answer=item['text'],ended=item['ended'],tokens=item['ids']))
            continue
        text=question+run.SUFFIX[layout]
        if pos!='full' and mode=='direct':
            z=direct_read(x,a,[x.template(text)[1]],edges,timed)[0]
        else:z=x.read([a],[text])[0]
        assert torch.isfinite(z).all()
        logits=z.tolist()
        scores=logits.copy()
        scores[layout]-=shift
        letter=int(scores[1]>scores[0])
        answers.append(dict(question=question,answer='yes' if letter==layout else 'no',letter='AB'[letter],
                            raw_AB_logits=logits,yes_margin=scores[layout]-scores[1-layout]))
    assert bytes(v.cpu().numpy())==raw
    response=dict(method=mode,format=job['format'],divisor=div,codec=codec,positions=pos,
                  acoustic_inputs=header['frames'] if pos=='full' else int(pos.split('_')[-1]),
                  seed=job['seed'] if mode=='rebind' else None,answers=answers)
    if job['format']=='binary':response.update(yes_option='AB'[layout],yes_logit_offset=shift)
    return response


@torch.no_grad()
def main(m,name):
    assert name.startswith('request_') and name.isidentifier()
    io=C/'requests'
    request=read(io/(name+'.json'))
    assert request['model']==m
    path=Path(request['record'])
    bankfile=A/m/'frame_pca.npz'
    assert sha(bankfile)==read(A/m/'frame_pca.json')['sha']
    x=load_model(m)
    bank=state(m,x.device)
    if request['action']=='write':
        import soundfile as sf
        assert set(request)=={'model','action','record','audio','divisor'}
        info=sf.info(request['audio'])
        if not 0<info.duration<=30:raise ValueError('Use one recording no longer than 30 seconds.')
        a=x.audio(str(Path(request['audio']).resolve()))
        record=write_record(a,bank)
        assert torch.isfinite(a).all() and torch.isfinite(unpack(record,bank)).all()
        raw=reduce_record(m,record.cpu().numpy().tobytes(),request['divisor'])
        header=check(m,raw)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as dest:dest.write(raw)
        result=header
    else:
        assert request['action']=='ask' and 'audio' not in request
        digest=sha(path)
        assert digest==request['sha256']
        result=predict(x,bank,m,request,path.read_bytes())
        assert sha(path)==digest
    out=dict(model=m,record=str(path),bytes=path.stat().st_size,sha256=sha(path),**result)
    (io/(name+'.result')).write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':main(*sys.argv[1:])
