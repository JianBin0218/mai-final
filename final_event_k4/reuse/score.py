"""Two separate phases. Only encode can open a waveform. Use dispatch.py for both."""
from worker import A,D,C,K,check_guard,load_model
check_guard()
import sys, os, gzip, json, time, hashlib
from pathlib import Path
import numpy as np
import torch, transformers
from design import MODELS,SEEDS,ORIGINAL,STAGES,MODES,groups,locked,read,sha,save,archive_paths
from train import run,save_gz
from reader import checkpoints,write_states,all_pairs,current,direct,prefix,ask
from acoustic import state,encode,decode
from memory import write_record,unpack

def old(model,device):
    writers=[]
    axes=[]
    for s in ORIGINAL:
        ck,p,_=archive_paths(model,s)
        writers.append(torch.load(ck,map_location=device,weights_only=True))
        axes.append(torch.load(p,map_location=device,weights_only=True))
    return writers,axes


def writing(x,c,weights,banks):
    path=c['path']
    assert sha(Path(path))==c['wave']
    a=x.audio(path)
    assert a.dtype==torch.bfloat16 and torch.isfinite(a).all() and a.ndim==2
    # The proposed acoustic records are constructed before any question access.
    packets={mode:write_record(a,banks['frame'],mode) for mode in ('q4','q8','bf')}
    packets['pool4']=encode(a,'pool4',None)
    packets['legacy']=encode(a,'legacy',banks['legacy'])
    assert set(packets)==set(MODES)
    assert all(p.dtype==torch.uint8 and p.shape==(8*a.size(1),) for p in packets.values())
    raw={k:v.cpu().numpy() for k,v in packets.items()}
    stems=c['stems']
    logits=dict(full=direct(x,a,stems))
    cache=prefix(x,a)
    for arm in ('matched','balanced','blind','original'):
        z=write_states(x,cache,[None] if arm=='blind' else stems,weights[arm])
        logits[arm]=all_pairs(x,z,stems)
        if arm=='original':
            # Conceptually prepend one signed coordinate for the corresponding question/seed.
            # The same 64-bin body is shared losslessly across the comparator's writes.
            header=torch.stack([v.flatten(1)@info['axis']-info['threshold']
                                for v,info in zip(z,weights['axes'])]).bfloat16()
            assert header.isfinite().all()
            raw['heads']=header.contiguous().view(torch.uint8).view(len(ORIGINAL),len(stems),2).cpu().numpy()
    x.audio.cache_clear()
    return raw,dict(wave=c['wave'],frames=len(a),audio_id=run.tensor_id(a),**to_lists(logits))


def to_lists(tensors):
    assert all(torch.isfinite(v).all() for v in tensors.values())
    return {k:v.tolist() for k,v in tensors.items()}


def reading(x,packets,stems,params,banks,spot):
    result={}
    for mode in ('q4','bf','q8'):
        record=packets[mode]
        before=run.tensor_id(record)
        a=unpack(record,banks['frame'],mode)
        assert a.isfinite().all()
        cache=prefix(x,a)
        z=write_states(x,cache,stems,params)
        if mode=='q4':
            # Each writer uses one stem. The diagonal gives a fresh current-question write.
            # Off-diagonals are the equal-cost, wrong-question control.
            result['cross']=all_pairs(x,z,stems)
            if spot:
                result['single']=ask(x,a,[stems[0]],params[:1])[0,0]
                result['single_direct']=direct(x,a,[stems[0]])[0]
                result['same_batch']=current(x,z,stems)
        else:
            result[mode+'_rebind']=current(x,z,stems)
        result[mode+'_direct']=direct(x,a,stems)
        assert run.tensor_id(record)==before
    for m in ('pool4','legacy'):
        # Both fixed length branches ignore original-text semantics. Legacy only uses its
        # header for exact repeats. The score script rejoins the stored sign at evaluation.
        a=decode(packets[m],m,banks.get(m),1)
        result[m]=direct(x,a,stems)
    result['header']=packets['heads'].contiguous().view(torch.bfloat16).float().squeeze(-1)
    return to_lists(result)


def forbidden(*args,**kwargs):
    raise AssertionError('Original audio and original writer cache are not accessible in read mode')


def packets_to_disk(path,entries):
    arrays={k:np.stack([r[k] for r in entries]) for k in entries[0]}
    assert all(a.dtype==np.uint8 for a in arrays.values())
    with path.with_suffix('.part').open('wb') as f:np.savez(f,**arrays)
    path.with_suffix('.part').replace(path)


def check_group(path,source,model,stage,key,tag,clips):
    d=json.loads(gzip.decompress(path.read_bytes()))
    assert (d['model'],d['key'],d['stage'],d['lock'])==(model,key,stage,tag)
    assert len(d['clips'])==len(clips)
    assert d['packets']==sha(source)
    if stage=='encode':
        assert [v['wave'] for v in d['clips']]==[c['wave'] for c in clips]
    return d['packets']


@torch.no_grad()
def main(model,stage):
    assert model in MODELS and stage in STAGES
    start=time.monotonic()
    tag=locked()
    folder=A/model/stage
    cache=C/'records'/model
    folder.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True,parents=True)
    done=A/model/'encode/complete.json'
    if stage=='decode':
        meta=read(done)
        assert meta['lock']==tag and meta['model']==model
    x=load_model(model)
    if stage=='decode':x.audio=x.prefix=forbidden
    weights={'matched':checkpoints(model,SEEDS,device=x.device)}
    if stage=='encode':
        for m in ('balanced','blind'):
            weights[m]=checkpoints(model,SEEDS,arm=m,device=x.device)
        weights['original'],weights['axes']=old(model,x.device)
    banks={'frame':state(model,x.device),'legacy':state(model,x.device,True)}
    output={}
    payloads={}
    for i,(key,clips) in enumerate(groups()):
        f=folder/(key+'.json.gz')
        source=cache/(key+'.npz')
        if not f.exists():
            scores=[]
            if stage=='encode':
                records=[]
                for c in clips:
                    p,v=writing(x,c,weights,banks)
                    records.append(p)
                    scores.append(v)
                packets_to_disk(source,records)
            else:
                assert sha(source)==meta['records'][source.name]
                with np.load(source,allow_pickle=False) as z:
                    arrays={k:torch.from_numpy(v).to(x.device) for k,v in z.items()}
                assert set(arrays)==set(MODES)|{'heads'}
                assert all(r.dtype==torch.uint8 and r.shape==(len(clips),8*x.m.embed.embedding_dim)
                           for m,r in arrays.items() if m!='heads')
                for j,c in enumerate(clips):
                    payload={k:v[j] for k,v in arrays.items()}
                    scores.append(reading(x,payload,c['stems'],weights['matched'],banks,j==0))
            save_gz(dict(model=model,stage=stage,lock=tag,key=key,packets=sha(source),clips=scores),f)
        payloads[source.name]=check_group(f,source,model,stage,key,tag,clips)
        output[f.name]=sha(f)
        if i==0 or (i+1)%8==0:
            print(model,stage,key,'finished',i+1,'elapsed',round(time.monotonic()-start,1),flush=True)
    assert locked()==tag
    info=dict(model=model,stage=stage,lock=tag,files=output,records=payloads,
        seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),
        physical=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,transformers=transformers.__version__,
        peak_mib=torch.cuda.max_memory_allocated()//2**20)
    save(folder/'complete.json',info)
    print('Verified',model,stage,len(output),'groups in',info['seconds'],flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
