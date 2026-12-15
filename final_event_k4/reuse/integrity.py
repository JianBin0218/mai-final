"""Independent CPU checks of byte layouts, arm construction and paired estimands.

This file never uses the study's arm builder or behavioral scorer. Commands
without --cache use only the small portable score archives.
"""
from pathlib import Path
from collections import Counter,defaultdict
import os,sys,json,gzip,hashlib
import numpy as np
from worker import A,C,D,K
from design import read,sha,save,locked,MODELS,SEEDS,ORIGINAL,groups,MODES

COUNTED=('match','match_pair','redirect','redirect_pair','both_correct')


def record(v,d,bits=4,div=1):
    assert v.ndim==1 and v.dtype==np.uint8 and len(v)*div==d*8
    frames=int.from_bytes(v[-2:].tobytes(),'little')
    assert 0<frames<=65535
    rank=min(1056,len(v)*8//(bits*frames))
    assert rank>0
    n=rank*frames
    if bits==4:
        data=np.empty((len(v)-2)*2,dtype=np.uint8)
        data[::2]=v[:-2]%16
        data[1::2]=v[:-2]//16
        assert np.max(data)<=14
    elif bits==8:
        data=v[:-2]
        assert not (data==128).any()
    else:
        assert bits==16
        data=v[:-2].view('<u2')
        assert not ((data&0x7f80)==0x7f80).any()
    assert not data[n:].any()
    assert n-len(data)<=16//bits
    return dict(frames=frames,rank=rank,omitted=max(0,n-len(data)),unused=max(0,len(data)-n)),data[:n]


def smaller(code,full,d,div):
    sm,digits=record(code,d,4,div)
    hi,big=record(full,d)
    t=hi['frames']
    assert t==sm['frames']
    positions=np.arange(len(digits))
    expected=big[(positions//sm['rank'])*hi['rank']+positions%sm['rank']]
    assert np.array_equal(digits,expected)
    return sm


def packets(model,key,expected,d,enc,dec,extras):
    p=C/'records'/model/(key+'.npz')
    assert sha(p)==expected
    with np.load(p,allow_pickle=False) as arr:records={k:arr[k] for k in arr}
    assert set(records)==set(MODES)|{'heads'}
    assert all(v.dtype==np.uint8 and v.shape==(len(enc),8*d) for k,v in records.items() if k!='heads')
    assert records['heads'].shape==(len(enc),3,3 if len(enc)==3 else 4,2)
    u16=records['heads'].copy().view('<u2').astype('<u4')
    scalar=(u16<<16).view('<f4')[...,0]
    assert np.isfinite(scalar).all() and np.array_equal(scalar,[v['header'] for v in dec])
    legacy=records['legacy'].view('<u2')
    assert not legacy[:,0].any() and not legacy[:,1+(4*d-1)//64*64:].any()
    for kk in ('legacy','pool4'):assert not ((records[kk].view('<u2')&0x7f80)==0x7f80).any()
    results=defaultdict(list)
    for i,c in enumerate(enc):
        for mode,b in [('bf',16),('q8',8),('q4',4)]:
            z,_=record(records[mode][i],d,b)
            assert z['frames']==c['frames']
            results[mode].append(z)
    if extras and key.startswith('familiar-'):
        pp=C/'rates'/model/(key+'.npz')
        assert sha(pp)==read(A/model/'rates.json')['files'][key]
        with np.load(pp,allow_pickle=False) as arr:
            for div in (2,4,8):
                data=arr[f'div{div}']
                for i,v in enumerate(data):
                    results['div'+str(div)].append(smaller(v,records['q4'][2*i],d,div))
    return results


def yes(a):
    v=np.asarray(a)
    assert np.isfinite(v).all() and v.shape[-2:]==(2,2)
    return np.argmax(v,axis=-1)==np.array([0,1])


def predictions(raw,new,n):
    # Outputs for one file, indexed by fit, initial question, target and order.
    def fixed(a):return np.repeat(a[:,None],n,axis=1)
    def diag(a):return np.stack([a[:,j,j] for j in range(n)],1)
    before=yes(raw['matched'])
    compressed=yes(new['cross'])
    direct=yes(new['q4_direct'])[None]
    out=dict(matched=before,rewrite=fixed(diag(before)),original=yes(raw['original']),
             balanced=yes(raw['balanced']),blind=np.repeat(yes(raw['blind']),n,1),
             full=fixed(yes(raw['full'])[None]),q4_early=compressed,
             rebind=fixed(diag(compressed)),direct=fixed(direct),pool4=fixed(yes(new['pool4'])[None]),
             legacy_acoustic=fixed(yes(new['legacy'])[None]))
    for mode in ('q8','bf'):
        out[mode+'_direct']=fixed(yes(new[mode+'_direct'])[None])
        out[mode+'_rebind']=fixed(yes(new[mode+'_rebind']))
    split=np.repeat(out['legacy_acoustic'],3,0)
    for j in range(n):
        split[:,j,j]=(np.asarray(new['header'])[:,j,None]>0)
    out['split']=split
    assert all(v.ndim==4 and v.shape[1:]==(n,n,2) for v in out.values())
    return out


def recount(p,truth):
    # p is [file, fit, initial, target, layout]. Find twin files by looking
    # for a fixed *present* source in the other slot. No bitwise twin lookup.
    n=p.shape[0]
    assert p.shape[2:]==(n,n,2)
    ok=p==truth[:,None,None,:,None]
    counts=defaultdict(list)
    def pair(initial,target,positive,negative,field):
        a=ok[positive,:,initial,target]
        b=ok[negative,:,initial,target]
        counts[field].append((a.astype(float)+b)*.5)
        counts[field+'_pair'].append(a&b)
    if n==4:
        for t in range(4):
            # Its complement is the only distinct column with the opposite label on every file.
            other=[j for j in range(4) if t!=j and np.any(truth[:,j]==truth[:,t])]
            assert len(other)==2
            for anchor in other:
                pos,=np.where(truth[:,anchor]&truth[:,t])[0]
                neg,=np.where(truth[:,anchor]&~truth[:,t])[0]
                pair(t,t,pos,neg,'match')
                for w in other:pair(w,t,pos,neg,'redirect')
            for c in range(4):
                counts['both_correct'].append(ok[c,:,t,other[0]]&ok[c,:,t,other[1]])
    else:
        assert n==3 and np.array_equal(truth,np.eye(3,dtype=bool))
        for t in range(3):
            for j in range(3):
                if j==t:continue
                old,=set(range(3))-{t,j}
                pair(t,t,t,j,'match')
                pair(old,t,t,j,'redirect')
                counts['both_correct'].append(ok[t,:,old,t]&ok[t,:,old,j])
    return {k:np.mean(np.stack(v),axis=(0,2)) for k,v in counts.items()}


def audit(m,tag,inspect,extras):
    root=A/m
    meta=read(root/'results.json')
    assert meta['lock']==tag
    width=read(root/'frame_pca.json')['width']
    records={s:read(root/s/'complete.json') for s in ('encode','decode')}
    for s,entry in records.items():
        assert sha(root/s/'complete.json')==meta['input'][s] and entry['lock']==tag
    dest=root/'observations.npz'
    assert sha(dest)==meta['observations']
    with np.load(dest,allow_pickle=False) as z:allobs={k:z[k] for k in z}
    comparisons=0
    methods=set()
    seen=Counter()
    digest=Counter()
    formats=defaultdict(Counter)
    rowcount=0
    for key,clips in groups():
        both=[]
        for s,pin in records.items():
            file=root/s/(key+'.json.gz')
            assert sha(file)==pin['files'][file.name]
            raw=json.loads(gzip.decompress(file.read_bytes()))
            payload=pin['records'][key+'.npz']
            assert raw['packets']==payload and raw['lock']==tag and raw['model']==m
            assert raw['key']==key and raw['stage']==s and len(raw['clips'])==len(clips)
            both.append(raw['clips'])
        assert records['encode']['records'][key+'.npz']==payload
        initial,final=both
        assert [v['wave'] for v in initial]==[x['wave'] for x in clips]
        digest.update(v['audio_id'] for v in initial)
        if inspect:
            results=packets(m,key,payload,width,initial,final,extras)
            for prefix,items in results.items():
                for entry in items:
                    formats[prefix][','.join(str(entry[x]) for x in ('frames','rank','omitted','unused'))]+=1
        rowcount+=len(clips)
        for timing in sorted(set(c['timing'] for c in clips)):
            cohort=clips[0]['tag']+'_'+timing
            assert meta['groups'][cohort][seen[cohort]]==key
            ix=[i for i,x in enumerate(clips) if x['timing']==timing]
            labels=np.array([clips[i]['bits'] for i in ix],dtype=bool)
            answers=[predictions(initial[i],final[i],len(ix)) for i in ix]
            methods.update(answers[0])
            for name in answers[0]:
                recomputed=recount(np.stack([x[name] for x in answers]),labels)
                for k in COUNTED:
                    manual=recomputed[k]
                    stored=allobs[f'{cohort}/{name}/{k}'][seen[cohort]]
                    assert np.array_equal(manual,stored),(m,key,timing,name,k,manual,stored)
                    comparisons+=manual.size
            seen[cohort]+=1
    assert len(methods)==16 and rowcount==1296 and sum(seen.values())==336
    assert seen=={k:len(v) for k,v in meta['groups'].items()}
    print('recount',m,len(methods),comparisons,rowcount,seen,flush=True)
    totals=dict(lock=tag,examples=rowcount,groups=seen,estimates_checked=int(comparisons),
                arms=sorted(methods),unique_features=len(digest),report=sha(root/'results.json'))
    save(root/'recount.json',totals)
    if inspect:
        summary=dict(**totals,record_bytes=8*width,format_key='frames,rank,missing_tail_coefficients,unused_codes',
                     includes_rates=extras,formats=formats)
        save(root/('local_records_rates.json' if extras else 'local_records.json'),summary)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    tag=locked()
    for m in MODELS:audit(m,tag,'--cache' in sys.argv,'--rates' in sys.argv)
