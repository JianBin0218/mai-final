"""Qwen reference offsets. Tests on earlier groups are used only for development."""
import os
import sys
import gzip
import json
import numpy as np
from background import ROOT,PLAN,stamp,folder,samples
from adaptive_report import cases,setup
from ordering import old
from background_score import block,summarize
from design import read,sha,SEEDS,locked,groups,save,A
from calibration import margins

OUT=ROOT/'background_development.json'


def pilot():
    root=ROOT/'adaptive_dev'
    cfg=read(root/'complete.json')
    assert cfg['job']==setup('qwen')
    data=[]
    names=[]
    for key,clips in cases():
        p=root/f'{key}.json.gz'
        assert sha(p)==cfg['files'][p.name]
        rec=json.loads(gzip.decompress(p.read_bytes()))
        assert rec['key']==key and rec['job']==cfg['job']
        assert [v['source'] for v in rec['clips']]==[c['wave'] for c in clips]
        data.append(block([v['answers'] for v in rec['clips']]))
        names.append(clips[0]['stems'])
    assert len(data)==16
    return data,names


def full():
    _,names,prior=old()
    matches=[]
    for key,c in groups():
        if not key.startswith('unseen-'):continue
        p=ROOT/'encode'/(key+'.json.gz')
        assert sha(p)==read(ROOT/'encode/complete.json')['files'][p.name]
        data=json.loads(gzip.decompress(p.read_bytes()))
        matches.append(block([v for v in data['clips'][::2]]))
        assert np.array_equal(matches[-1]['rewrite'],prior['rewrite'][len(matches)-1])
        matches[-1]['frame']=prior['rebind'][len(matches)-1]
    assert len(matches)==64
    return matches,names


def screen(res):
    s=res['summary']
    rates={k:v['match_pair']['mean'] for k,v in s.items()}
    passed=rates['frame_rank']>rates['frame'] and rates['frame_rank']>=rates['matched']-5.
    return passed,rates


def run(check):
    tag=stamp()
    bank=samples('dev',check)
    opts=read(A/'lock.json')['bootstrap']
    f=ROOT/'results.json'
    base=read(f)['conditions']['unseen_seq']
    obs=summarize(*full(),bank,opts)
    passed,rates=screen(obs)
    for k,r in [('frame','rebind'),('rewrite','rewrite'),('matched','matched')]:
        for name in ('match','redirect','match_pair','redirect_pair','both_correct'):
            assert obs['summary'][k][name]==base['summary'][r][name]
    ordering=read(ROOT/'ordering.json')
    assert ordering['primary']==sha(f)
    assert np.isclose(obs['global']['oracle']['mean'],ordering['summary']['rebind']['ceilings']['global']['paired'])
    report=ROOT/'adaptive_development.json'
    detail=summarize(*pilot(),bank,opts,extra=False)
    pilot_scores=read(report)
    for k,s in pilot_scores['summary'].items():
        for name in ('match','redirect','match_pair','redirect_pair','both_correct'):
            assert detail['summary'][k][name]==s[name]
    assert stamp()==tag
    save(OUT,dict(plan=tag,background=sha(folder('dev')/'complete.json'),primary=sha(f),
        pilot=sha(report),advance=passed,all64=obs,pilot16=detail))
    for n,u in [(64,obs),(16,detail)]:
        print(n,'development',[(k,round(v['match_pair']['mean'],2)) for k,v in u['summary'].items()])
    print('Global oracle',obs['global']['oracle']['mean'],'advance',passed)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    run('--cache' in sys.argv)
