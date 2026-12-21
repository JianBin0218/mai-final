"""Revisit the device change without altering any of the main scores."""
import gzip
import json
import os
import sys
import numpy as np
from worker import A,C
from design import read,sha,save,locked
from sources import digest
from metrics import independent,summarize,arms,pred
from controls_report import mainstudy as study

FIELDS=('match_pair','redirect_pair','redirect','both_correct')


def setup():
    paths=('DEVICE.md','device_report.py','device_run.py','memory.py','acoustic.py','reader.py','analyze.py')
    return dict(lock=locked(),files={k:sha(A/k) for k in paths})


def main(check):
    cfg=read(A/'lock.json')
    m='dasheng'
    root=A/m
    folder=root/'one_device'
    meta=read(folder/'complete.json')
    job=meta['job']
    assert job==dict(study=setup(),model=m,previous=sha(root/'encode/complete.json'))
    previous={k:read(root/k/'complete.json') for k in ('encode','decode')}
    assert all(d['torch']==meta['hardware']['torch'] for d in previous.values())
    assert len(meta['files'])==80 and cfg['choices'][m]['method']=='direct'
    cases=0
    same=0
    equal=0
    changed=0
    records=[]
    diagnostics={}
    for key,clips,enc,dec in study.trials(m,cfg,job['study']['lock']):
        if not key.startswith('familiar-'):continue
        p=folder/(key+'.json.gz')
        assert sha(p)==meta['files'][p.name]
        r=json.loads(gzip.decompress(p.read_bytes()))
        assert r['job']==job and r['hardware']==meta['hardware'] and r['key']==key
        controls=arms(enc[::2],dec[::2])
        if check:
            with np.load(C/'records'/m/(key+'.npz'),allow_pickle=False) as f:v=f['q4'][::2]
        for i,(row,c,e) in enumerate(zip(r['clips'],clips[::2],enc[::2],strict=True)):
            cases+=1
            assert row['source']==c['wave']==e['wave']
            assert (row['fresh']==row['original'])==(row['changed']==0)
            if check:assert digest(v[i].tobytes())==row['original']
            same+=int(e['audio_id']==row['audio_id'])
            equal+=int(row['changed']==0)
            changed+=row['changed']
        values={}
        for k in ('matched','fresh','stored'):
            y=np.stack([z['answers'][k] for z in r['clips']])
            assert np.isfinite(y).all()
            a=y.swapaxes(0,1) if k=='matched' else independent(y[None])
            z=controls['matched' if k=='matched' else 'direct']
            assert z.shape==a.shape
            item=diagnostics.setdefault(k,dict(total=0,changes=0,max_difference=0.))
            pv,pz=pred(a),pred(z)
            if k!='matched':pv,pz=pv[:,:,0],pz[:,:,0]
            item['total']+=pv.size
            item['changes']+=int((pv!=pz).sum())
            item['max_difference']=max(item['max_difference'],float(np.abs(a-z).max()))
            x=summarize(a,a)
            values[k]={f:x[f] for f in FIELDS}
        records.append(values)
    assert cases==320 and len(records)==80
    d=study.Draws(len(records),cfg['bootstrap'])
    table={k:{f:np.stack([r[k][f] for r in records]) for f in FIELDS} for k in records[0]}
    s={k:{f:d.estimate(v) for f,v in data.items()} for k,data in table.items()}
    comp={k+'-matched':{f:d.estimate(table[k][f]-table['matched'][f]) for f in FIELDS}
          for k in ('stored','fresh')}
    tests={k:{ci:study.decision(s,comp,k,ci) for ci in ('groups','crossed')} for k in ('stored','fresh')}
    result=dict(model=m,n=80,lock=locked(),manifest=sha(folder/'complete.json'),
        source_devices={k:r['device'] for k,r in previous.items()},device=meta['hardware'],same_audio=same,
        same_code=equal,bytes_changed=changed,total_bytes=cases*8*3584,diagnostics=diagnostics,
        summary=s,contrasts=comp,tests=tests)
    print(result['source_devices'],result['device']['name'],'pairs',cases,'same features',same,
          'same code',equal,'byte changes',changed,diagnostics)
    print(tests)
    save(root/'device_results.json',result)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main('--cache' in sys.argv)
