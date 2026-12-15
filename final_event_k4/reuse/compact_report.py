"""Paired comparison to equal-sized fixed-layout Opus packets."""
import os,sys
import numpy as np
from worker import A
from design import groups,read,save,sha,locked,MODELS
from compact_design import DIVISORS,STAGES,stamp
from controls_report import mainstudy as analysis,read_group
from metrics import arms,summarize,independent

FIELDS=('match_pair','redirect_pair','redirect','both_correct')
INTERVALS=('groups','crossed')


def signals(rows,readout):
    v=np.asarray([s[readout] for s in rows])
    assert np.isfinite(v).all()
    return independent(v.swapaxes(0,1) if readout=='rebind' else v[None])


def report(m,tag):
    meta=read(A/'compact.json')['groups']
    spec=read(A/'compact_lock.json')
    conf=read(A/'lock.json')
    root=A/m
    flow=spec['policy'][m]
    base=read(root/'controls.json')
    assert base['policy']==flow
    index={k:read(root/('control_'+k)/'complete.json') for k in ('rates','compact')}
    assert index['compact']['job']==dict(model=m,stamp=tag)
    assert len(index['compact']['files'])==80
    assert index['rates']['job']['source']==sha(root/'rates.json')
    assert spec['lock']==base['lock']==index['rates']['job']['lock']
    rows=[]
    for key,clips,enc,dec in analysis.trials(m,conf,spec['lock']):
        if key not in meta:continue
        pair=clips[::2]
        full=arms(enc[::2],dec[::2])
        ctrl={t:read_group(root/('control_'+t),x,key,pair) for t,x in index.items()}
        outputs=dict(matched=full['matched'],raw_direct=full['full'],raw_rebind=full['rewrite'])
        for d in DIVISORS:
            entries=[r[str(d)] for r in ctrl['compact']]
            for j,c in enumerate(entries):
                assert c['packet']==meta[key][j][m][str(d)]['packet']
                assert c['frames']==enc[j*2]['frames']
            for method in STAGES:
                suffix=f'{d}_{method}'
                outputs['opus'+suffix]=signals(entries,method)
                outputs['code'+suffix]=(full[method] if d==1 else
                    signals([r[f'div{d}'] for r in ctrl['rates']],method))
        results={}
        for k,y in outputs.items():
            one=summarize(y,outputs['raw_direct' if k.endswith('_direct') else 'raw_rebind'])
            results[k]={q:one[q] for q in FIELDS}
        rows.append(results)
    assert len(rows)==80
    draws=analysis.Draws(len(rows),conf['bootstrap'])
    data={k:{q:np.stack([r[k][q] for r in rows]) for q in FIELDS} for k in rows[0]}
    summary={k:{q:draws.estimate(v) for q,v in x.items()} for k,x in data.items()}
    contrasts={}
    tests={}
    for d in DIVISORS:
        for method in STAGES:
            key=f'{d}_{method}'
            c,p,t='code'+key,'opus'+key,'raw_'+method
            check=('q4' if d==1 else 'div'+str(d))+'_'+method
            for metric in FIELDS:
                assert summary[c][metric]==base['summary'][check][metric]
            for a,b in ((c,p),(c,t),(p,t),(c,'matched'),(p,'matched')):
                contrasts[a+'-'+b]={q:draws.estimate(data[a][q]-data[b][q]) for q in FIELDS}
            diff=contrasts[c+'-'+p]['redirect_pair']
            tests[key]={ci:dict(over_packet=diff[ci][0]>0,code=analysis.decision(summary,contrasts,c,ci),
                                packet=analysis.decision(summary,contrasts,p,ci)) for ci in INTERVALS}
            if method==flow:
                print(m,key,'code',round(summary[c]['redirect_pair']['mean'],2),
                      'Opus',round(summary[p]['redirect_pair']['mean'],2),
                      'gain',round(diff['mean'],2),'CI',diff['groups'])
    highlighted=str(spec['highlight'])+'_'+flow
    out=dict(model=m,lock=spec['lock'],stamp=tag,files=sha(root/'control_compact/complete.json'),
         n=len(rows),policy=flow,highlight=highlighted,tests=tests,summary=summary,contrasts=contrasts,
         units='percent or percentage points')
    save(root/'compact_comparison.json',out)
    return tests[highlighted]


def main():
    tag=stamp()
    rows={m:report(m,tag) for m in MODELS}
    joint={ci:dict(advantage=all(r[ci]['over_packet'] for r in rows.values()),
                    retention_and_gain=all(r[ci]['code']['passed'] for r in rows.values()))
             for ci in INTERVALS}
    print('Highlighted one eighth',joint)
    save(A/'compact_checks.json',dict(stamp=tag,joint=joint,models=rows))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
