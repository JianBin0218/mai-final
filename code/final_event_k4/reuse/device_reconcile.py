"""Identify the hardware for the actual primary rows and independently recount the repeat.

A resumed stage manifest names the last worker. All original MiDashengLM
primary output hashes are in the preceding A6000 worker's snapshot.
"""
import os
import sys
import gzip
import json
from collections import defaultdict
import numpy as np
from worker import A
from design import groups,read,sha,save,locked
from integrity import recount,yes
from primary_receipt import weights,estimate,SCALE
from device_report import setup

ROOT=A/'dasheng'
INFERENCE=ROOT/'one_device'
CAPTURE=A/'resume_decode02.json'
RESULT=ROOT/'device_results.json'


def checked(path,expected):
    assert sha(path)==expected
    return json.loads(gzip.decompress(path.read_bytes()))


def primary():
    tag=locked()
    seq=read(A/'lock.json')
    params=read(INFERENCE/'complete.json')
    first=read(ROOT/'encode/complete.json')
    capture=read(CAPTURE)
    early=capture['event']
    assert capture['lock']==tag and early['model']=='dasheng' and early['args']==['decode']
    assert early['task']=='score' and early['action']=='exit' and early['rc']!=0
    assert early['device']=='NVIDIA RTX A6000' and early['gpu']=='0'
    assert params['hardware']['name']==first['device'] and params['hardware']['gpu']==first['physical']
    assert params['job']==dict(study=setup(),model='dasheng',previous=capture['previous'])
    assert sha(ROOT/'encode/complete.json')==capture['previous']
    metrics=defaultdict(list)
    change=defaultdict(int)
    same=0
    equal=0
    used=0
    for key,clips in groups():
        if not key.startswith('familiar-'):continue
        p=key+'.json.gz'
        a=checked(ROOT/'encode'/p,first['files'][p])
        b=checked(ROOT/'decode'/p,capture['completed'][p])
        c=checked(INFERENCE/p,params['files'][p])
        assert a['lock']==b['lock']==tag and c['job']==params['job']
        assert a['key']==b['key']==c['key']==key and c['hardware']==params['hardware']
        before=a['clips'][::2]
        after=c['clips']
        for old,new,target in zip(before,after,clips[::2],strict=True):
            assert old['wave']==target['wave']==new['source']
            same+=int(old['audio_id']==new['audio_id'])
            equal+=int(new['fresh']==new['original'])
            used+=1
        truth=np.array([t['bits'] for t in clips[::2]],bool)
        for method in ('matched','fresh','stored'):
            values=yes(np.stack([t['answers'][method] for t in after]))
            if method=='matched':
                base=yes(np.stack([t['matched'] for t in before]))
                calls=values
            else:
                base=yes(np.stack([t['q4_direct'] for t in b['clips'][::2]]))
                calls=np.repeat(values[:,None,None],4,axis=2)
            assert base.shape==values.shape
            change[method]+=int(np.count_nonzero(base!=values))
            for field,x in recount(calls,truth).items():
                if field=='match':continue
                metrics[method,field].append(np.broadcast_to(x,(6,)))
    assert used==320 and len(params['files'])==80
    draw=weights(seq['bootstrap'])
    values={k:np.stack(v)*SCALE for k,v in metrics.items()}
    assert all(np.array_equal(a,np.round(a)) for a in values.values())
    tests={}
    all_stats={}
    for method in ('fresh','stored'):
        def delta(t):
            return estimate((values[method,t]-values['matched',t]).astype(np.int64),draw)
        results={t:delta(t) for t in ('match_pair','redirect_pair','redirect','both_correct')}
        single=estimate(values[method,'redirect'].astype(np.int64),draw)
        all_stats[method]=dict(differences=results,single=single)
        tests[method]={k:bool(results['match_pair'][k][0]>=-5 and results['redirect_pair'][k][0]>0
                            and single[k][0]>50.) for k in ('groups','crossed')}
    result=dict(lock=tag,reader_snapshot=sha(CAPTURE),source_devices=dict(encode=first['device'],decode=early['device']),
              manifest=sha(INFERENCE/'complete.json'),same_audio=same,same_code=equal,changes=dict(change),
              tests=tests,values=all_stats)
    print('Retained',same,equal,'of',used,'changed decisions',dict(change),'status',tests)
    print('Fresh paired changes',*[all_stats['fresh']['differences'][t] for t in ('match_pair','redirect_pair')])
    return result


def reconcile(r):
    full=read(RESULT)
    complete=read(ROOT/'decode/complete.json')
    assert full['manifest']==r['manifest'] and full['lock']==r['lock']
    for name,h in read(CAPTURE)['completed'].items():assert complete['files'][name]==h
    assert full['same_code']==r['same_code'] and full['same_audio']==r['same_audio']
    assert r['changes']=={k:v['changes'] for k,v in full['diagnostics'].items()}
    for method,checks in r['tests'].items():
        assert all(full['tests'][method][k]['passed']==flag for k,flag in checks.items())
        for metric,v in r['values'][method]['differences'].items():
            for key,value in v.items():
                actual=full['contrasts'][method+'-matched'][metric][key]
                assert np.allclose(actual,value,rtol=0.,atol=1.e-10)
    # The initial report labels the stage by its last worker, whose device
    # can differ from the actual reader of the complete familiar cohort.
    full.update(source_devices=r['source_devices'],reader_snapshot=r['reader_snapshot'],
                final_reader_device=complete['device'],integer_check=r['values'])
    save(RESULT,full)
    print('Primary reader identity verified and device results reconciled.')


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    data=primary()
    if '--primary-only' not in sys.argv:reconcile(data)
