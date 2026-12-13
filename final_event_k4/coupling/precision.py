"""Numerical audit of original writers at the bfloat16 precision used for native reads."""
import argparse
import gzip
import json
import os
import numpy as np

from pairing import D,C,MODELS,ORIGINAL,save,read,sha
from replay import summarize

PROTOCOL = 'ebc6dd04ec88d6ed136f0d760386e3ea9002b396747667d3bd1c79dac59fe414'
OTHER = np.array([[2,3],[2,3],[0,1],[0,1]])
ALT = [1,0,3,2]
CONDITIONS = ('intact','edit','sham','center')
GEOM = ('initial_gap','edit_distance','sham_distance','distance_error',
        'donor_error','sham_leak','center_error')


def project(old, z, r, names):
    import torch
    from verify_states import array_hash
    d,u,t,bank = old
    gaps = np.array(r['shift'],'f')[:,None]
    ctrl = np.array(r['control'],'f')[:,None]
    center = np.array(r['coord'][0],'f')[:,None]
    arrays = np.stack([z, z+gaps*d, z+ctrl*u, z-center*d])
    assert r['hashes'] == [[array_hash(v) for v in a] for a in arrays]
    # The input cast follows run.Experiment.read. Only the probe uses double accumulation.
    x,e,s,m = torch.from_numpy(arrays).to(torch.bfloat16).double().numpy()
    assert np.isfinite(x).all() and np.isfinite(e).all() and np.isfinite(s).all()
    length = np.linalg.norm(e-x,axis=1)
    sham = np.linalg.norm(s-x,axis=1)
    metrics = np.stack([abs(gaps[:,0]), length, sham, abs(length-sham),
                        abs((e-x[ALT])@d), abs((s-x)@d), abs(m@d-t)],axis=1)
    w = np.stack([bank[k][0] for k in names]).astype(float)
    b = np.array([bank[k][1] for k in names],float)
    margins = (np.stack([x,e,s,m])@w.T)+b
    return margins[:,np.arange(4)[:,None],OTHER].transpose(1,0,2),metrics


def extract(model):
    from verify_states import get
    path = D/model
    complete = read(path/'test/complete.json')
    old = [get(model, s) for s in ORIGINAL]
    scores, geometry = [],[]
    for tag, groups in read(D/'mixtures.json').items():
        for g, group in enumerate(groups):
            name = f'{tag}-{g:02d}'
            f = C/'states'/model/(name+'.npz')
            p = path/'test'/(name+'.json.gz')
            assert sha(f)==complete['states'][f.name] and sha(p)==complete['files'][p.name]
            rec = json.loads(gzip.decompress(p.read_bytes()))
            with np.load(f,allow_pickle=False) as state:
                original = state['ref']
            for i,c in enumerate(group['clips']):
                actual = rec['clips'][i]
                assert c['path']==actual['path']
                cases = [project(axis, z[0], r, c['stems']) for axis,z,r in
                         zip(old, original[i], actual['ref'])]
                scores.append(np.stack([a for a,_ in cases]))
                geometry.append(np.stack([v for _,v in cases]))
    f = path/'precision.npz'
    with f.with_suffix('.part').open('wb') as out:
        np.savez_compressed(out,score=np.stack(scores),geom=np.stack(geometry),
                            digest=sha(path/'test/complete.json'),plan=PROTOCOL)
    f.with_suffix('.part').replace(f)


def verify(model):
    path = D/model
    info = read(path/'test/complete.json')
    file = path/'precision.npz'
    with np.load(file,allow_pickle=False) as f:
        assert str(f['digest']) == sha(path/'test/complete.json') and str(f['plan'])==PROTOCOL
        score,geom = f['score'],f['geom']
    assert score.shape==(640,3,4,4,2) and geom.shape==(640,3,4,len(GEOM))
    assert np.isfinite(score).all() and np.isfinite(geom).all() and (geom>=0).all()
    np.testing.assert_array_equal(abs(geom[...,1]-geom[...,2]),geom[...,3])
    previous = read(path/'summary.json')['datasets']
    i, seen = 0, 0
    output = {}
    for tag, groups in read(D/'mixtures.json').items():
        stored,labels=[],[]
        for j, group in enumerate(groups):
            p = path/'test'/f'{tag}-{j:02d}.json.gz'
            assert sha(p)==info['files'][p.name]
            rec = json.loads(gzip.decompress(p.read_bytes()))['clips']
            for c,a in zip(group['clips'],rec):
                assert c['path']==a['path'] and c['timing']==('seq','overlap')[i%2]
                stored.append([r['ridge'] for r in a['ref']])
                labels.append(np.asarray(c['bits'])[OTHER])
                i+=1
        n = len(groups)
        offset = i-8*n
        base = np.array(stored)>0
        quant = score[offset:i]>0
        assert quant.shape==base.shape
        truth = np.asarray(labels)[:,None,:,None,:]
        allstats = {}
        for key,values in [('accuracy',quant==truth),('archived',base==truth),('disagree',quant!=base)]:
            v = values.reshape(n,4,2,3,4,4,2).mean(axis=(1,4,6)) # group,timing,seed,condition
            for index,name in enumerate(CONDITIONS):
                allstats[name+'_'+key] = v[:,:,:,index]
        for name in CONDITIONS:
            allstats[name+'_difference'] = allstats[name+'_accuracy']-allstats[name+'_archived']
        scaled = geom[offset:i].reshape(n,4,2,3,4,len(GEOM)).mean(axis=(1,4))
        output[tag]={}
        for j,timing in enumerate(('seq','overlap')):
            table=summarize({k:v[:,j,:] for k,v in allstats.items()})
            standard=previous[tag][timing]['est']['reference']
            for name in CONDITIONS:
                np.testing.assert_allclose(table[name+'_archived'],standard['ridge_'+name],rtol=0,atol=1.e-9)
            distances = scaled[:,j].mean((0,1))
            assert distances[0]>0
            output[tag][timing]=dict(est=table,mean_lengths=dict(zip(GEOM,distances.tolist())),
                                     relative=dict(zip(GEOM,(distances/distances[0]).tolist())))
        seen+=int((quant!=base).sum())
    assert i==640 and score.size==61440
    record=dict(model=model,checked=score.size,disagree=seen,checksum=sha(file),plan=PROTOCOL,
                design=info['design'],datasets=output)
    save(path/'precision.json',record)
    print(model, 'bfloat16 decision mismatches',seen,'/',score.size,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-states',action='store_true',help='Restore post-cast scores from local FP32 states')
    args=parser.parse_args()
    assert __debug__ and sha(D/'PRECISION.md')==PROTOCOL
    if args.from_states:
        import torch
        assert len(os.sched_getaffinity(0))<=4 and not torch.cuda.is_available()
        torch.set_num_threads(1)
    for m in MODELS:
        if args.from_states:
            extract(m)
        verify(m)


if __name__=='__main__':
    main()
