"""Run the locked screen and check the unmatched pilot-only control separately.

The reference protocol intentionally has no uniform reference scores. The
original final consistency loop expected every earlier method in the bank.
Verify its raw summary from its own 16 groups without creating a new cutoff.
"""
import json
import gzip
import os
import sys
import numpy as np
from background_dev import (A,ROOT,OUT,read,save,sha,folder,samples,stamp,pilot,full,
                            cases,screen,summarize)
from background_score import measures,Draws
from calibration import margins

MAIN=('match','redirect','match_pair','redirect_pair','both_correct')


def pilot_only(opts):
    root=ROOT/'adaptive_dev'
    pins=read(root/'complete.json')
    rows=[]
    for key,g in cases():
        p=root/f'{key}.json.gz'
        assert sha(p)==pins['files'][p.name]
        record=json.loads(gzip.decompress(p.read_bytes()))
        assert [r['source'] for r in record['clips']]==[c['wave'] for c in g]
        z=np.stack([r['answers']['uniform'] for r in record['clips']]).swapaxes(0,1)
        assert z.shape==(6,4,4,2,2)
        rows.append(measures(margins(z.astype(float))))
    assert len(rows)==16
    draws=Draws(16,opts)
    return {field:draws.estimate(np.stack([r[field] for r in rows])) for field in MAIN}


def run(check):
    tag=stamp()
    bank=samples('dev',check)
    opts=read(A/'lock.json')['bootstrap']
    f=ROOT/'results.json'
    base=read(f)['conditions']['unseen_seq']
    obs=summarize(*full(),bank,opts)
    passed,_=screen(obs)
    for k,r in [('frame','rebind'),('rewrite','rewrite'),('matched','matched')]:
        for name in MAIN:assert obs['summary'][k][name]==base['summary'][r][name]
    ordering=read(ROOT/'ordering.json')
    assert ordering['primary']==sha(f)
    assert np.isclose(obs['global']['oracle']['mean'],ordering['summary']['rebind']['ceilings']['global']['paired'])
    report=ROOT/'adaptive_development.json'
    detail=summarize(*pilot(),bank,opts,extra=False)
    raw=read(report)['summary']
    assert raw.keys()-detail['summary'].keys()=={'uniform'}
    check_only=pilot_only(opts)
    for k,s in raw.items():
        q=check_only if k=='uniform' else detail['summary'][k]
        for name in MAIN:assert q[name]==s[name]
    assert stamp()==tag
    save(OUT,dict(plan=tag,background=sha(folder('dev')/'complete.json'),primary=sha(f),
        pilot=sha(report),advance=passed,all64=obs,pilot16=detail))
    for n,u in [(64,obs),(16,detail)]:
        print(n,'development',[(k,round(v['match_pair']['mean'],2)) for k,v in u['summary'].items()])
    print('Global oracle',obs['global']['oracle']['mean'],'advance',passed)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    run('--cache' in sys.argv)
