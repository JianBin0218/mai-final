"""Separate matching full-audio answers from matching the human references.

This is a descriptive recount. Use the already locked formats and resampling
clusters. Neither the codec nor its primary generation test changes here.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import unicodedata

import numpy as np

A=Path(__file__).resolve().parent
NUMBERS='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
CODES=('frame','adaptive','opus')
PARTS=('same_right','other_right','lost','same_wrong','other_wrong','fixed')
CHECKS=('any','literal','exact_full')
FIELDS=PARTS+CHECKS+('token_same','full_correct','kept')
P=A/'reply_plan.json'


def read(p):return json.loads(p.read_bytes())


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def normal(value):
    s=unicodedata.normalize('NFKC',value).casefold()
    tokens=''.join(ch if ch.isalnum() else ' ' for ch in s).split()
    if len(tokens)==1 and tokens[0] in NUMBERS:return str(NUMBERS.index(tokens[0]))
    return ' '.join(tokens)


def counts(raw,word,refs):
    truth={normal(s) for s in refs}
    assert '' not in truth
    first,now=normal(raw['text']),normal(word['text'])
    assert first  # Nonempty for every native reference in the archived study.
    a,b=first in truth,now in truth
    same=first==now
    literal=word['text'].strip().casefold() in {s.strip().casefold() for s in refs}
    indicators=[same and a,(not same) and a and b,a and not b,
                same and not a,(not same) and not a and not b,(not a) and b,
                b,literal,same,raw['ids']==word['ids'],a,a and b]
    out=np.array(indicators,np.int64)
    assert out[:6].sum()==1 and len(out)==len(FIELDS)
    return out


def read_samples(m,config,report):
    root=A/m
    tables={}
    for stage,digest in list(report['source'].items())+[('prior',report['baseline'])]:
        path=root/('open_baseline' if stage=='prior' else 'reply_'+stage)
        assert sha(path/'complete.json')==digest
        tables[stage]=path,read(path/'complete.json')['files']
    def fetch(stage,key):
        base,files=tables[stage]
        path=base/(key+'.json.gz')
        assert sha(path)==files[path.name]
        item=json.loads(gzip.decompress(path.read_bytes()))
        assert item['key']==key
        return (item if stage=='prior' else item['result'])['outputs']
    gold={**read(A/'open_references.json')['answers'],**read(A/'reply_annotations.json')['labels']}
    trials={}
    for key in config['swap']:
        raw=fetch('prior' if key.startswith('c') else 'write',key)['full']
        methods={**fetch('read',key),**fetch('opus',key)}
        assert len(raw)==2
        trials[key]=np.array([[counts(y,h,r) for y,h,r in zip(raw,methods[method],gold[key],strict=True)]
                              for method in CODES])
    return trials


def verify(a):
    assert a.dtype==np.int64
    row=dict(zip(FIELDS,a.T,strict=True))
    assert np.array_equal(row['full_correct'],row['kept']+row['lost'])
    assert np.array_equal(row['any'],row['kept']+row['fixed'])
    assert np.array_equal(row['kept'],row['same_right']+row['other_right'])
    assert np.array_equal(row['exact_full'],row['same_right']+row['same_wrong'])


def estimates(data,ref,rows):
    verify(data)
    s=data.sum(0)
    n=len(data)*4
    samples=rows@data
    assert rows.shape==(20000,len(data))
    scale=100/n
    assert np.all(samples[:,:6].sum(1)==s[:6].sum())
    low,hi=np.quantile(samples,[.025,.975],axis=0)*scale
    out={}
    for j,key in enumerate(FIELDS):
        ci=[float(low[j]),float(hi[j])]
        value=float(s[j]*scale)
        out[key]=dict(count=int(s[j]),mean=value,per_seed=[value],groups=ci,crossed=ci)
        if key in CHECKS:
            src=ref[key]
            assert abs(src['mean']-value)<1e-9
            for kind in ('groups','crossed'):
                np.testing.assert_allclose(src[kind],ci,atol=1e-9,rtol=0)
    return out


def analyze(m):
    path=A/m/'reply_results.json'
    config=read(P)
    rep=read(path)
    decision=read(A/'reply_decision.json')
    assert rep['plan']==decision['plan']==sha(P) and sha(path)==decision['models'][m]
    data=read_samples(m,config,rep)
    results={}
    for cohort,prefix in config['study'].items():
        r=rep['conditions'][cohort]
        swap=config['swap']
        pairs=[(k,v) for k,v in sorted(swap.items()) if k[0] in prefix and k<v]
        assert len(pairs)==r['clusters'] and all(swap[v]==k and v[0]==k[0] for k,v in pairs)
        table=np.stack([(data[k]+data[v]).sum(1) for k,v in pairs])
        assert table.shape==(len(pairs),len(CODES),len(FIELDS))
        assert np.all(table[:,:,:6].sum(2)==4)
        assert (table[:,:,FIELDS.index('full_correct')]==table[:,0:1,FIELDS.index('full_correct')]).all()
        rng=np.random.default_rng(config['bootstrap']['groups'])
        rows=rng.multinomial(len(pairs),np.ones(len(pairs))/len(pairs),20000)
        stats,changes={},{}
        for j,k in enumerate(CODES):
            stats[k]=estimates(table[:,j],r['summary'][k],rows)
            if k=='adaptive':continue
            name='adaptive-'+k
            changes[name]=estimates(table[:,CODES.index('adaptive')]-table[:,j],r['contrasts'][name],rows)
        results[cohort]=dict(n=4*len(pairs),clusters=len(pairs),summary=stats,contrasts=changes)
        if cohort=='primary':
            for k,v in stats.items():
                print(m,k,'six cells',[v[t]['count'] for t in PARTS], 'same tokens',v['token_same']['count'])
            for k,v in changes.items():
                print(m,k,'kept, fixed, same_right, same_wrong, exact',[
                      [round(z,2) for z in (v[t]['mean'],*v[t]['groups'])] for t in
                      ('kept','fixed','same_right','same_wrong','exact_full')])
    return dict(report=sha(path),samples=results)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    doc=dict(plan=sha(P),program=sha(Path(__file__)),models={m:analyze(m) for m in ('qwen','dasheng')})
    target=A/'word_agreement.json'
    temp=target.with_suffix('.part')
    temp.write_text(json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temp.replace(target)
