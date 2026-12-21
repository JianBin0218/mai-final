"""Independently recount both question assignments at both coding levels on four readers."""
import gzip
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import numpy as np

A=Path(__file__).resolve().parent
MODELS={'qwen':6,'dasheng':6,'meralion':3,'voxtral':3}
STEPS=('raw_first','raw_current','code_first','code_current')
PROTOCOL=A/'BINDING_EFFECTS.md'


def read(p):return json.loads(p.read_bytes())


def sha(p):return sha256(p.read_bytes()).hexdigest()


def matrix(rows,arm,n):
    z=np.asarray([r[arm] for r in rows])
    assert z.shape==(4,n,4,4,2,2) and np.isfinite(z).all()
    return (z[...,0]>=z[...,1])==np.array([True,False])


def observations(p,y):
    """Independent integer counts per fit, scaled to 64 per quartet."""
    assert p.shape[0]==4 and p.shape[2:]==(4,4,2) and y.shape==(4,4)
    assert p.dtype==y.dtype==bool and (y.sum(1)==2).all() and (y.sum(0)==2).all()
    def vector():return np.zeros(p.shape[1],np.int64)
    early,late,cap,single=[vector() for _ in range(4)]
    edges=0
    for i,j in combinations(range(4),2):
        targets=np.flatnonzero(y[i]!=y[j])
        if len(targets)==4:continue
        assert len(targets)==2 and y[i,targets].sum()==1
        edges+=1
        for w in np.flatnonzero(y[i]==y[j]):
            # One edge has two unchanged initial prompts and two changed targets.
            a,b=targets
            same_i=p[i,:,w,a]==p[i,:,w,b]
            same_j=p[j,:,w,a]==p[j,:,w,b]
            opposite=p[i,:,w,a]!=p[j,:,w,a]
            cap+=2*(2-same_i-same_j+(same_i&same_j&opposite)).sum(1)
            for k in targets:
                first=(p[i,:,w,k]==y[i,k])&(p[j,:,w,k]==y[j,k])
                left=p[i,:,k,k]==y[i,k]
                right=p[j,:,k,k]==y[j,k]
                early+=2*first.sum(1)
                late+=2*(left&right).sum(1)
                single+=left.sum(1)+right.sum(1)
    assert edges==4 and (early<=cap).all() and (cap<=64).all()
    assert (late<=single).all() and (single<=64).all()
    return early,late,cap,single


def numbers(raw,code,y):
    a,b,cap,_=observations(raw,y)
    c,d,cap_code,single=observations(code,y)
    data=dict(zip(STEPS,(a,b,c,d)))
    data.update(raw_cap=cap,code_cap=cap_code,raw_bound=b-cap,code_bound=d-cap_code,
            timing_raw=b-a,timing_code=d-c,coding_first=c-a,coding_current=d-b,
            interaction=(d-c)-(b-a),net=d-a,new_single=single)
    assert np.array_equal(data['timing_raw']+data['coding_current'],data['net'])
    assert np.array_equal(data['coding_first']+data['timing_code'],data['net'])
    assert np.array_equal(data['interaction'],data['coding_current']-data['coding_first'])
    return data


def estimates(data,plan,n):
    """Apply common group and writer multiplicities to each paired count contrast."""
    g=len(data)
    assert plan['n']==20000
    def weights(k,count):
        rng=np.random.default_rng(plan[k])
        return rng.multinomial(count,np.full(count,1/count),plan['n'])
    rows,cols=weights('groups',g),weights('seeds',n)
    scale=100/(g*n*64)
    def endpoints(samples):
        assert samples.shape==(20000,) and samples.dtype==np.int64
        v=np.partition(samples,[499,500,19499,19500])
        return [(int(v[499])+39*int(v[500]))*scale/40,(39*int(v[19499])+int(v[19500]))*scale/40]
    result={}
    for key in data[0]:
        x=np.stack([v[key] for v in data])
        assert x.shape==(g,n) and x.dtype==np.int64
        counted=rows@x
        result[key]=dict(mean=int(x.sum())*scale,groups=endpoints(counted.sum(1)),
            crossed=endpoints((counted*cols).sum(1)),per_seed=(x.sum(0)*(scale*n)).tolist())
    return result


def same(x,y):
    for k in ('mean','per_seed','groups','crossed'):
        assert np.allclose(x[k],y[k],rtol=0,atol=1e-9),(k,x[k],y[k])


def compare(stats,report,bounds):
    s=report['summary']
    d=report['contrasts']
    for key,arm in zip(STEPS,('matched','rewrite','q4_early','rebind'),strict=True):
        same(stats[key],s[arm]['redirect_pair'])
    same(stats['raw_current'],s['matched']['match_pair'])
    same(stats['code_current'],s['q4_early']['match_pair'])
    same(stats['code_current'],s['rebind']['match_pair'])
    same(stats['new_single'],s['rebind']['redirect'])
    same(stats['net'],d['rebind-matched']['redirect_pair'])
    same(stats['coding_current'],d['rebind-matched']['match_pair'])
    same(stats['timing_code'],d['rebind-q4_early']['redirect_pair'])
    same(stats['raw_cap'],bounds['matched']['row_ceiling'])
    same(stats['code_cap'],bounds['q4_early']['row_ceiling'])
    for mode in ('groups','crossed'):
        lower=[stats[key][mode][0] for key in ('net','coding_current','new_single')]
        passed=lower[0]>0 and lower[1]>=-5 and lower[2]>50
        assert passed==report['tests']['rebind'][mode]['passed']


def measure(m,source,config):
    root=A/m
    n=MODELS[m]
    primary=n==6
    summary='results' if primary else 'transfer'
    files=['encode/complete.json','decode/complete.json',summary+'.json']
    if primary:files.append('bounds.json')
    enc,dec,doc=[read(root/f) for f in files[:3]]
    records={}
    for cohort,expected in [('familiar',80),('unseen',64)]:
        data=[]
        for group in source[cohort]:
            key=cohort+'-'+str(group['index']).zfill(2)
            assert key in config['groups'] and group['index']==len(data)
            clips=group['clips'][::2]
            assert len(clips)==4 and all(c['timing']=='seq' for c in clips)
            def capture(stage,index):
                p=root/stage/(key+'.json.gz')
                assert sha(p)==index['files'][p.name]
                x=json.loads(gzip.decompress(p.read_bytes()))
                assert (x['model'],x['stage'],x['key'])==(m,stage,key)
                return x['clips'][::2 if primary else 1],x['packets' if primary else 'packet']
            raw,before=capture('encode',enc)
            code,after=capture('decode',dec)
            assert after==before and [r['wave'] for r in raw]==[r['wave'] for r in clips]
            data.append(numbers(matrix(raw,'matched' if primary else 'cross',n),matrix(code,'cross',n),
                                np.array([c['bits'] for c in clips],bool)))
        assert len(data)==expected
        label=cohort+('_seq' if primary else '')
        report=doc['conditions'][label]
        bounds=read(root/'bounds.json')['conditions'][label] if primary else report['summary']
        record=records[cohort]=estimates(data,config['bootstrap'],n)
        compare(record,report,bounds)
        print(m,cohort,'timing raw, coded, coding first, current, interaction, net',
              [round(record[k]['mean'],3) for k in
               ('timing_raw','timing_code','coding_first','coding_current','interaction','net')],flush=True)
    return dict(fits=n,sources={k:sha(root/k) for k in files},results=records)


if __name__=='__main__':
    assert os.sched_getaffinity(0)<=set(range(4)) and __debug__
    source=read(A/'rendered.json')
    config=read(A/'lock.json')
    results={m:measure(m,source,config) for m in MODELS}
    final=dict(method=sha(Path(__file__)),analysis=sha(PROTOCOL),lock=sha(A/'lock.json'),
               sources=sha(A/'rendered.json'),models=results)
    path=A/'binding_effects.json'
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(final,indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)
