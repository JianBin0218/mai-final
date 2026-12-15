"""Use the exact binary-question file for isolated human short-answer reads."""
from worker import A,C,D,check_guard,load_model
check_guard()
from pathlib import Path
import gzip,json,sys,os,time
import torch
from design import MODELS,SEEDS,sha,read,save
from crowd_design import packet,stamp as binary_stamp
from open_design import stamp
from generate import ask_words,interface
from acoustic import state
from memory import unpack
from train import run,save_gz
from score import forbidden
from reader import prefix,write_states,checkpoints


def writer_states(x,a,questions,p):
    cache=prefix(x,a)
    return torch.cat([write_states(x,cache,questions,p[j:j+2]) for j in range(0,len(p),2)])


def short(x,m,z,questions):
    # One generated answer per seed and question.
    return ask_words(x,m,[(t,q) for seed in z for t,q in zip(seed,questions,strict=True)])


def baseline(x,m,key,case,weights,info):
    p=Path(case['path'])
    assert sha(p)==case['source']
    z=x.audio(str(p))
    row=A/m/'crowd_encode'/(key+'.json.gz')
    assert sha(row)==info['files'][row.name]
    checks=json.loads(gzip.decompress(row.read_bytes()))
    assert checks['key']==key and checks['wave']==case['source'] and checks['features']==run.tensor_id(z)
    q=case['questions']
    answers=dict(full=ask_words(x,m,[(z,text) for text in q],chunk=2),
                 text=ask_words(x,m,[(None,text) for text in q]))
    w=writer_states(x,z,case['initial']+q,weights)
    assert w.shape[:3]==(len(SEEDS),6,4)
    answers['matched']=ask_words(x,m,[(t,text) for seed in w[:,:4] for t in seed for text in q])
    answers['rewrite']=short(x,m,w[:,4:],q)
    x.audio.cache_clear()
    return answers


def retrieve(x,m,key,case,weights,info,bank):
    def recover(k):
        src=packet(m,k)
        assert sha(src)==info['archive'][k]
        payload=src.read_bytes()
        raw=torch.frombuffer(bytearray(payload),dtype=torch.uint8).to(x.device)
        restored=unpack(raw,bank)
        assert restored.isfinite().all()
        return restored
    q=case['questions']
    out={}
    for prefix0,index in [('',key),('swap_',case['other'])]:
        if index is None:continue
        z=recover(index)
        out[prefix0+'direct']=ask_words(x,m,[(z,text) for text in q],chunk=2)
        rep=writer_states(x,z,q,weights)
        out[prefix0+'rebind']=short(x,m,rep,q)
        assert sha(packet(m,index))==info['archive'][index]
    return out


@torch.no_grad()
def main(m,stage):
    assert m in MODELS and stage in ('baseline','read')
    sig=stamp()
    base=binary_stamp()
    pins=[read(A/m/f'crowd_{s}/complete.json') for s in ('encode','decode')]
    info=pins[0]
    assert all(t['stamp']==base and t['archive']==info['archive'] for t in pins)
    prompts=read(A/'open_prompts.json')
    assert len(prompts)==len(info['archive'])==473
    folder=A/m/('open_'+stage)
    folder.mkdir(exist_ok=True)
    x=load_model(m)
    if stage=='read':x.audio=x.prefix=forbidden
    bank=state(m,x.device)
    weights=checkpoints(m,SEEDS,device=x.device)
    _,eos,pad=interface(x,m)
    start=time.perf_counter()
    files={}
    for i,(key,item) in enumerate(sorted(prompts.items(),key=lambda t:-t[1]['duration'])):
        f=folder/(key+'.json.gz')
        if not f.exists():
            if stage=='baseline':out=baseline(x,m,key,item,weights,info)
            else:out=retrieve(x,m,key,item,weights,info,bank)
            x.template.cache_clear()
            save_gz(dict(model=m,key=key,stamp=sig,stage=stage,archive=info['archive'][key],
                 swap_archive=info['archive'].get(item['other']),outputs=out),f)
        data=json.loads(gzip.decompress(f.read_bytes()))
        assert data['key']==key and data['model']==m and data['stage']==stage and data['stamp']==sig
        assert data['archive']==info['archive'][key] and data['swap_archive']==info['archive'].get(item['other'])
        files[f.name]=sha(f)
        if i==0 or (i+1)%25==0:print(m,stage,i+1,'elapsed',round(time.perf_counter()-start,1),flush=True)
    assert stamp()==sig
    save(folder/'complete.json',dict(model=m,stage=stage,stamp=sig,eos=eos,padding=pad,files=files,
        source=sha(A/m/'crowd_encode/complete.json'),seconds=time.perf_counter()-start,
        device=torch.cuda.get_device_name(),torch=torch.__version__,peak_mib=torch.cuda.max_memory_allocated()//2**20))
if __name__=='__main__':main(*sys.argv[1:])
