"""Independent complete primary recount at the MiDashengLM interruption.

Only the 80 primary sequential groups are read. The other conditions will
be analyzed separately after retrieval. No partial group or rounded rate.
"""
from collections import defaultdict
import os
import sys
import gzip
import json
import numpy as np
from worker import A,C
from design import MODELS,groups,locked,read,sha
from integrity import recount,predictions
from sources import freeze

OUT=A/'primary_receipt.json'
COUNT=80
SCALE=64
KEY='familiar_seq'


def measured(m,tag,cache):
    p=A/m/'encode/complete.json'
    d=A/'resume_decode02.json' if m=='dasheng' else A/m/'decode/complete.json'
    source=read(p)
    capture=read(d)
    assert tag==capture['lock']==source['lock'] and source['model']==m
    if m=='dasheng':
        assert capture['previous']==sha(p) and capture['event']['model']==m
        manifest=capture['completed']
    else:
        assert capture['records']==source['records']
        manifest=capture['files']
    data=defaultdict(list)
    keys=[]
    for key,clips in groups():
        if not key.startswith('familiar-'):continue
        assert len(clips)==8 and [v['timing'] for v in clips]==['seq','overlap']*4
        keys.append(key)
        rows=[]
        packet=source['records'][key+'.npz']
        if cache:assert packet==sha(C/'records'/m/(key+'.npz'))
        for stage,index in [('encode',source['files']),('decode',manifest)]:
            path=A/m/stage/(key+'.json.gz')
            assert sha(path)==index[path.name]
            r=json.loads(gzip.decompress(path.read_bytes()))
            assert (r['packets'],r['stage'],r['key'],r['model'],r['lock'])==(packet,stage,key,m,tag)
            assert len(r['clips'])==8
            rows.append(r['clips'][::2])
        assert [r['wave'] for r in rows[0]]==[c['wave'] for c in clips[::2]]
        choices=[predictions(b,y,4) for b,y in zip(*rows,strict=True)]
        truth=np.array([c['bits'] for c in clips[::2]],dtype=bool)
        assert np.all(truth.sum(0)==2) and np.all(truth.sum(1)==2)
        for k in ('matched','direct','rebind','q4_early'):
            v=recount(np.array([c[k] for c in choices]),truth)
            for field,value in v.items():
                t=np.broadcast_to(value,(6,))*SCALE
                assert np.all(t==np.round(t))
                data[k,field].append(t.astype(np.int64))
    assert keys==[f'familiar-{i:02d}' for i in range(COUNT)]
    return {k:np.stack(v) for k,v in data.items()},dict(writer=sha(p),reader=sha(d))


def weights(plan):
    def sample(n,key):
        p=np.repeat(1./n,n)
        return np.random.default_rng(plan[key]).multinomial(n,p,size=plan['n'])
    return sample(COUNT,'groups'),sample(6,'seeds')


def estimate(v,w):
    groups,cols=w
    assert v.shape==(COUNT,6)
    hits=groups@v
    denom=SCALE*COUNT*6
    def interval(y):
        assert y.shape==(20000,)
        a=np.sort(y)
        # NumPy linear percentiles at (n-1)/40 and (n-1)*39/40.
        return [float(100*(a[k]*(40-t)+a[k+1]*t)/(40*denom))
                for k,t in (divmod(19999*i,40) for i in (1,39))]
    return dict(mean=float(100*v.sum()/denom),groups=interval(hits.sum(1)),
                crossed=interval((hits*cols).sum(1)))


def run(cache=False):
    tag=locked()
    cfg=read(A/'lock.json')
    weights_pair=weights(cfg['bootstrap'])
    report={}
    checks={}
    for m in MODELS:
        table,inputs=measured(m,tag,cache)
        policy=cfg['choices'][m]['method']
        summary=defaultdict(dict)
        diffs=defaultdict(dict)
        for (key,name),v in table.items():
            summary[key][name]=estimate(v,weights_pair)
            if key=='matched':continue
            for old in (('matched','q4_early','direct') if key=='rebind' else ('matched',)):
                diffs[key+'-'+old][name]=estimate(v-table[old,name],weights_pair)
        report[m]=dict(inputs=inputs,policy=policy,summary=summary,contrasts=diffs)
        delta=diffs[policy+'-matched']
        checks[m]={}
        for ci in ('groups','crossed'):
            passed=(delta['redirect_pair'][ci][0]>0. and delta['match_pair'][ci][0]>=-5.
                    and summary[policy]['redirect'][ci][0]>50.)
            checks[m][ci]=passed
        print(m,policy,checks[m])
        for k in ('matched',policy):
            print(k,{f:round(v['mean'],4) for f,v in summary[k].items()})
        print('new',delta['redirect_pair'],'original',delta['match_pair'],'single',summary[policy]['redirect'])
    assert locked()==tag
    return dict(lock=tag,condition=KEY,n=COUNT,models=report,checks=checks)


def compare(out):
    for m,v in out['models'].items():
        final=read(A/m/'results.json')
        assert final['lock']==out['lock'] and final['policy']==v['policy']
        region=final['conditions'][KEY]
        assert region['n']==out['n']
        for section in ('summary','contrasts'):
            for method,metrics in v[section].items():
                for field,record in metrics.items():
                    for test,num in record.items():
                        actual=region[section][method][field][test]
                        assert np.allclose(num,actual,atol=1.e-10,rtol=0.),(m,section,method,field,test)
        for ci,result in out['checks'][m].items():
            assert result==region['tests']['policy'][ci]['passed']
    print('Complete primary sample agrees with all original and crossed primary endpoints.')


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    observed=run('--cache' in sys.argv)
    if '--capture' in sys.argv:freeze(OUT,observed)
    else:compare(observed)
    assert read(OUT)==observed
