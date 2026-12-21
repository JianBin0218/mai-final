"""Separate exact-count gate for the four-position, within-record question response fit."""
from worker import A,C,D,K
from design import read,save,sha
from response_probes import QUESTIONS,config
from calibration import margins,adjust,dev_rows
from measures import BITS,pred
from slot_report import eval_mode
import gzip,json,os,sys
import numpy as np

PLAN=A/'response_plan.json'
PINS=('response_fit.py','response_probes.py','response_report.py','response_run.py',
      'test_response.py','reader.py','trace_memory.py','RESPONSE.md','worker.py',
      'calibration.py','slot_report.py')


def settings():
    old=read(D/'mixtures.json')['FSD'][:32]
    assert all(not set(c['stems']).intersection(QUESTIONS) for g in old for c in g['clips'])
    current=read(A/'rendered.json')
    assert all(not set(c['stems']).intersection(QUESTIONS) for k,v in current.items() if k!='home' for g in v for c in g['clips'])
    return dict(groups=list(range(12)),earlier=sha(D/'mixtures.json'),bank=list(QUESTIONS),
        before=sha(A/'lock.json'),spec=config(),first='qwen',writer=17,
        code={p:sha(A/p) for p in PINS},run=sha(K/'run.py'),counts=sha(D/'measures.py'))


def verify():
    assert settings()==read(PLAN)
    return sha(PLAN)


def exact(z):
    assert z.shape[1:]==(1,4,4,2,2)
    one=pred(z)[:,0]==BITS[None,:,:,None]
    hits=[]
    for q in range(4):
        for a in range(4):
            b=a^(2 if q<2 else 1)
            if a<b:hits.append(one[:,a,q,:]&one[:,b,q,:])
    hits=np.stack(hits)
    assert hits.size==len(z)*16
    return int(hits.sum())


def gate(m,data):
    x=data['results']
    method=max(('raw','offset'),key=lambda k:x['48']['rebind'][k]['hits'])
    a,b=(x[k]['rebind'][method]['hits'] for k in ('0','48'))
    c,n=data['ref_hits'],data['total']
    return dict(model=m,method=method,warm=a,final=b,target=c,out_of=n,
             passed=20*(c-b)<=n and b>a)


def check_row(raw,settings):
    assert len(raw['items'])==4
    for row in raw['items']:
        teacher=np.array(row['teacher'])
        assert teacher.shape==(32,2) and np.isfinite(teacher).all()
        curve=np.array(row['steps'])
        assert curve.shape==(48,3) and np.isfinite(curve).all() and curve.min()>-1.e-5
        assert row['seconds']>0
        for k in settings['keep']:
            q=row['summary'][str(k)]
            assert len(q['parts'])==3 and np.all(np.isfinite(q['parts']))
            # Independently recompute the teacher/student divergence on all probe margins.
            v=np.array(q['margin'])
            assert v.shape==teacher.shape
            a=v/settings['temperature']
            b=teacher/settings['temperature']
            prob=1./(1+np.exp(-b))
            kl=np.logaddexp(0.,a)-np.logaddexp(0.,b)-(a-b)*prob
            assert abs(q['parts'][2]-kl.mean()*settings['weight'])<1.e-5
            assert len(row['file'][str(k)])==64


def report(m,cache):
    folder=A/m/'trace/response'
    meta=read(folder/'complete.json')
    job=meta['job']
    assert job['model']==m and job['plan']==verify()
    assert len(meta['files'])==12
    clips=read(D/'mixtures.json')['FSD'][:12]
    if cache:
        index=C/'features'/m/'dev'/'complete.json'
        assert job['features']==sha(index)
    rows=[]
    for i,g in enumerate(clips):
        file=folder/f'{i:02}.json.gz'
        assert meta['files'][file.name]==sha(file)
        raw=json.loads(gzip.decompress(file.read_bytes()))
        assert raw['job']==job and raw['group']==i
        assert [r['wave'] for r in raw['items']]==[c['wave'] for c in g['clips'][::2]]
        check_row(raw,config())
        for j,r in enumerate(raw['items']):
            for k,h in r['file'].items():
                if cache:
                    p=C/'four_inputs'/m/f'{i:02}-{j}-{k}.bf16'
                    assert sha(p)==h and p.stat().st_size=={'qwen':32768,'dasheng':28672}[m]
        rows.append(raw['items'])
    ref=dev_rows(m)['matched'][:12,:1]
    n=16*len(ref)
    results={}
    for s in config()['keep']:
        k=str(s)
        all_parts=np.array([v['summary'][k]['parts'] for g in rows for v in g])
        entry=dict(loss=float(all_parts.sum(1).mean()),parts=all_parts.mean(0).tolist())
        for name in ('direct','rebind'):
            u=np.array([[r['read'][k][name] for r in g] for g in rows])
            z=u[:,None] if name=='direct' else u.swapaxes(1,2)
            assert z.shape==ref.shape
            marg=margins(z)
            loo=np.stack([adjust(h,np.median(marg[np.arange(len(z))!=i].reshape(-1,2),axis=0))
                         for i,h in enumerate(z)])
            scores={}
            for which,t in [('raw',z),('offset',loo)]:
                val=eval_mode(t)
                hits=exact(t)
                assert abs(val['match_pair']-100*hits/n)<.001
                scores[which]=dict(hits=hits,**val)
            entry[name]=dict(offsets=np.median(marg.reshape(-1,2),axis=0).tolist(),**scores)
        results[k]=entry
    r=dict(results=results,ref_hits=exact(ref),total=n,manifest=sha(folder/'complete.json'),
         median_seconds=float(np.median([v['seconds'] for g in rows for v in g])),
         all_improved=int(sum(sum(v['summary']['0']['parts'])>sum(v['summary']['48']['parts']) for g in rows for v in g)))
    assert abs(100*r['ref_hits']/n-eval_mode(ref)['match_pair'])<.001
    r['gate']=gate(m,r)
    save(folder/'results.json',r)
    print('Response fit',r['gate'],round(r['median_seconds'],3),'seconds per file')
    return r['gate']


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--freeze' in sys.argv:
        assert not PLAN.exists() and not (A/'qwen/trace/response').exists()
        assert not read(A/'window_checks.json')['expand']
        save(PLAN,settings())
    tag=verify()
    print('Question-response screen',tag)
    if '--report' in sys.argv:
        gate_q=report('qwen','--cache' in sys.argv)
        if gate_q['passed'] and '--first' not in sys.argv:report('dasheng','--cache' in sys.argv)
    if '--advance' in sys.argv:
        assert read(A/'qwen/trace/response/results.json')['gate']['passed']
