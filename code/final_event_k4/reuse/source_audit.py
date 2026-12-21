"""Offline verification against local recordings, codec packets and training features.

This program never downloads data or writes to the inputs. The portable replay
makes no claim to have repeated these checks without the local files.
"""
import hashlib, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from worker import K,A,D,C
from design import locked,MODELS,read,sha,save
from family_design import FAMILIES
from render import fingerprint
import recordings, streams


def files():
    fsd,home=recordings.verify_selection()
    rows=read(A/'rendered.json')
    parents=set()
    derived=set()
    for name,groups in fsd.items():
        for group,r in zip(groups,rows[name],strict=True):
            for item,entry in zip(group,r['sources'],strict=True):
                p=C/'audio'/item['name']
                assert sha(p)==entry['sha256']==item['sha256']
                assert fingerprint(p)==entry['pcm']
                parents.add(entry['pcm'])
            for q in r['clips']:
                assert sha(Path(q['path']))==q['wave']
                derived.add(q['wave'])
    for group,rec in zip(home,rows['home'],strict=True):
        for item,q in zip(group,rec['clips'],strict=True):
            p=Path(q['path'])
            assert p==C/'domestic'/item['name']
            assert sha(p)==q['wave'] and fingerprint(p)==q['pcm']
            parents.add(q['pcm'])
            derived.add(q['wave'])
    assert len(parents)==720 and len(derived)==1296
    crowd=read(A/'crowd.json')
    for name,h in crowd['official_md5'].items():
        if name.endswith('.csv'):
            assert hashlib.md5((C/'crowd'/name).read_bytes()).hexdigest()==h
    other=set()
    for r in crowd['recordings']:
        p=Path(r['path'])
        assert sha(p)==r['wave'] and fingerprint(p)==r['pcm']
        s=sf.info(p)
        assert (s.frames,s.samplerate,s.duration)==(r['frames'],r['rate'],r['duration'])
        other.add(r['pcm'])
    assert len(other)==473 and not other&parents
    return dict(parent_pcm=len(parents),scored_waveforms=len(derived),clotho_pcm=len(other),
                common_pcm=len(other&parents))


def streams_check(tag):
    rec=read(A/'streams.json')
    assert rec['lock']==tag and rec['constructor']==sha(A/'streams.py')
    assert rec['libsndfile']==sf.__libsndfile_version__
    count=0
    for key,j,c in streams.items():
        old=rec['manifest'][key][str(j)]
        assert sha(Path(c['path']))==c['wave']
        for m in MODELS:
            raw=streams.stream_path(m,key,j).read_bytes()
            assert old[m]['source']==c['wave']
            assert old[m]['limit']==8*read(A/m/'frame_pca.json')['width']
            streams.verify(raw,old[m])
            count+=1
    assert count==896
    return count


def matrices(m):
    train=read(D/'training.json')
    pin=read(A/m/'frame_pca.json')
    folder=C/'features'/m/'train'
    index=folder/'complete.json'
    assert sha(index)==pin['feature_index'] and pin['training']==sha(D/'training.json')
    hashes=read(K/'waveform_sha256.json')['esc']
    archive=A/m/'frame_pca.npz'
    assert sha(archive)==pin['sha'] and archive.stat().st_size==pin['bytes']
    idx=read(index)
    assert idx['model']==pin['model']==m
    assert len(train)==len(idx['records'])==192
    sampled=[]
    for i,c in enumerate(train):
        row=idx['records'][str(i)]
        p=folder/f'{i}.pt'
        assert row['path']==c['path'] and sha(p)==row['sha256']
        assert row['wave']==hashes[c['path']]==sha(Path(c['path']))
        x=torch.load(p,map_location='cpu',weights_only=True)
        assert x.dtype==torch.bfloat16 and tuple(x.shape)==(row['frames'],pin['width'])
        assert len(x)>=32 and torch.isfinite(x).all()
        sampled.append(x[[(2*j+1)*len(x)//64 for j in range(32)]].float().numpy())
    x=np.concatenate(sampled)
    assert len(x)==pin['samples']==6144
    with np.load(archive,allow_pickle=False) as out:
        center,basis,rms=(out[k] for k in ('center','basis','rms'))
    r=pin['rank']
    assert r==min(pin['width'],1056) and basis.shape==(pin['width'],r)
    assert np.array_equal(x.mean(0),center)
    x-=center
    # Check eigenvectors without relying on the signs chosen by a second eigensolver.
    cov=x.T@x/len(x)
    var=np.linalg.eigvalsh(cov)[::-1][:r]
    assert np.allclose(np.maximum(1.e-12,var)**.5,rms,rtol=5.e-5,atol=2.e-6)
    assert np.allclose(basis.T@basis,np.eye(r),rtol=0,atol=3.e-6)
    resid=np.linalg.norm(cov@basis-basis*var)/np.linalg.norm(cov)
    assert resid<3.e-6
    for n,v in pin['coverage'].items():
        assert np.isclose(var[:int(n)].sum()/np.trace(cov),v,atol=1.e-6,rtol=0)
    dev=0
    if m in MODELS:
        droot=folder.parent/'dev'
        clips=[c for g in read(D/'mixtures.json')['FSD'][:32] for c in g['clips'][::2]]
        meta=read(droot/'complete.json')
        assert len(clips)==len(meta['records'])==128
        for i,c in enumerate(clips):
            info=meta['records'][str(i)]
            assert sha(droot/f'{i}.pt')==info['sha256']
            assert c['path']==info['path'] and c['wave']==info['wave']==sha(Path(c['path']))
            dev+=1
    return dict(training=len(train),midpoints=len(x),development=dev,rank=r,
                basis=sha(archive),eigen_residual=float(resid))


def main(partial):
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    assert not torch.cuda.is_available()
    tag=locked()
    result=dict(lock=tag,inputs=files(),opus_packets=streams_check(tag),transforms={})
    print(result,flush=True)
    for m in list(MODELS)+([] if partial else list(FAMILIES)):
        result['transforms'][m]=matrices(m)
        print(m,result['transforms'][m],flush=True)
    if not partial:save(A/'source_audit.json',result)


if __name__=='__main__':
    main('--primary-only' in sys.argv)
