"""Compute storage-matched transfers for the two independent decoder families."""
import os,sys,json,gzip,collections
import numpy as np
from pathlib import Path
from worker import A,K,C
from design import sha,read,save
from family_design import stamp,P,FAMILIES,parts,packet,basis,ORIGINAL
from metrics import check_inputs,independent,FIELDS
from bounds import count,application,aggregate,replay


def arms(raw,q4):
    assert len(raw)==len(q4)==4 and [v['frames'] for v in raw]==[v['frames'] for v in q4]
    def unpack(cells):
        c=np.stack([r['cross'] for r in cells]).swapaxes(0,1)
        a=np.stack([r['direct'] for r in cells])[None]
        assert c.shape==(3,4,4,4,2,2) and a.shape==(1,4,4,2,2)
        assert np.isfinite(c).all() and np.isfinite(a).all()
        d=np.arange(4)
        return c,independent(c[:,:,d,d]),independent(a)
    mat,rewrite,full=unpack(raw)
    early,late,direct=unpack(q4)
    return dict(matched=mat,rewrite=rewrite,full=full,q4_early=early,rebind=late,direct=direct)


def grouped(m,sig,verify):
    root=A/m
    records={s:read(root/s/'complete.json') for s in ('encode','decode')}
    assert records['encode']['packets']==records['decode']['packets']
    pin=basis(m)
    width=read(root/'frame_pca.json')['width']
    assert read(root/'frame_pca.json')['feature_index']==sha(root/'training_features.json')
    batches=collections.defaultdict(list)
    for s,r in records.items():
        assert len(r['files'])==len(r['packets'])==144
        assert (r['stamp'],r['model'],r['stage'],r['basis'])==(sig,m,s,pin)
    for key,clips in parts():
        cohort=clips[0]['tag']
        check_inputs(clips,'seq')
        result={}
        for stage,r in records.items():
            f=root/stage/(key+'.json.gz')
            assert sha(f)==r['files'][f.name]
            trial=json.loads(gzip.decompress(f.read_bytes()))
            assert (trial['stamp'],trial['model'],trial['stage'],trial['key'])==(sig,m,stage,key)
            assert trial['basis']==pin and trial['packet']==r['packets'][key]
            result[stage]=trial['clips']
        assert [v['wave'] for v in result['encode']]==[c['wave'] for c in clips]
        if verify:
            p=packet(m,key)
            assert sha(p)==r['packets'][key]
            with np.load(p,allow_pickle=False) as f:
                a=f['code']
            assert a.dtype==np.uint8 and a.shape==(4,8*width)
            assert [int.from_bytes(v[-2:].tobytes(),'little') for v in a]==[v['frames'] for v in result['encode']]
        z=arms(result['encode'],result['decode'])
        report={k:count(v) for k,v in z.items()}
        report['check']=application(z['matched'],z['rebind'])
        report['timing']=application(z['q4_early'],z['rebind'])
        batches[cohort].append(report)
    assert len(batches['familiar'])==80 and len(batches['unseen'])==64
    return batches


def analyze(m,sig,config,verify):
    study=replay()
    target={}
    for group,rows in grouped(m,sig,verify).items():
        draw=study.Draws(len(rows),config['bootstrap'])
        est={k:aggregate([r[k] for r in rows],draw) for k in rows[0]}
        diffs={}
        for a,b in [('rebind','matched'),('direct','matched'),('rebind','q4_early'),('rebind','direct')]:
            diffs[a+'-'+b]={k:draw.estimate(np.stack([r[a][k]-r[b][k] for r in rows])) for k in FIELDS}
        tests={a:{v:study.decision(est,diffs,a,v) for v in ('groups','crossed')} for a in ('rebind','direct')}
        target[group]=dict(n=len(rows),summary=est,contrasts=diffs,tests=tests)
        print(m,group,'Matched, Rebind, Direct',
            [round(est[k]['redirect_pair']['mean'],2) for k in ('matched','rebind','direct')],tests['rebind']['groups'],flush=True)
    save(A/m/'transfer.json',dict(model=m,stamp=sig,conditions=target,seeds=list(ORIGINAL)))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    sig=stamp()
    config=read(A/'lock.json')
    for m in FAMILIES:analyze(m,sig,config,'--packets' in sys.argv)
    assert stamp()==sig
