"""Freeze the pre-test decision rule, inputs, reference weights and worker code."""
from worker import K,A,C,D
from sources import freeze,read,sha,save
from pairing import MODELS,SEEDS,ORIGINAL,archive_paths
from pathlib import Path
import sys,os

ORDER=('familiar','unseen','home')
MODES=('q4','bf','q8','pool4','legacy')
STAGES=('encode','decode')

def groups():
    data=read(A/'rendered.json')
    assert set(data)==set(ORDER)
    for name in ORDER:
        for g in data[name]:
            idx=g['index']
            assert len(g['clips'])==(3 if name=='home' else 8)
            assert all(c['tag']==name and c['group']==idx for c in g['clips'])
            yield f'{name}-{idx:02d}',g['clips']


def rule(model):
    initial=read(A/model/'pilot_dev.json')
    check=read(A/model/'development.json')
    direct=initial['q4_direct']['redirect_pair']
    rebind=check['q4']['summary']['redirect_pair'][0]/100.
    return dict(method='rebind' if rebind>direct else 'direct',direct=direct,rebind=rebind,
                groups=32,criterion='development complementary-pair accuracy, tie to direct')


def configure():
    paths=[A/q for q in ('SOURCES.md','PROTOCOL.md','selection.sha256','triads.json','sources.json','exclusions.json',
            'rendered.json','pcm.json','inventory.py','allocate.py','recordings.py','dev_report.py','development.py',
            'potential.py','pilot.py','pilot_report.py','fit.py','acoustic.py','memory.py','worker.py','dispatch.py',
            'reader.py','design.py','score.py','metrics.py','analyze.py','test_metrics.py','test_record.py','COMPARISONS.md','extract.py')]
    paths.extend(D/q for q in ('fit_design.json','training.json','measures.py','pairing.py','train.py',
                         'sources.py','render.py','domestic_audio.py','fetch.py'))
    paths.extend(K/q for q in ('run.py','repair/experiment.py','third_model/run_dasheng.py',
                  'evidence_scope/same_card.py','decision_axis/experiment_axis.py','split_store/codec.py','wave_cache/prepare_codec.py'))
    paths.extend(Path(q) for q in ('b2_mixtures.py','b3_latent.py','baseline.py'))
    for m in MODELS:
        paths.extend(A/m/q for q in ('pilot_dev.json','development.json','frame_pca.json','frame_pca.npz',
                                     'pilot/complete.json','development/complete.json'))
        paths.append(K/'split_store'/m/'basis.pt')
        assert sha(A/m/'frame_pca.npz')==read(A/m/'frame_pca.json')['sha']
        for seed in ORIGINAL:
            ck,direction,_=archive_paths(m,seed)
            assert sha(direction)==read(direction.parent/'audit.json')['axis_sha256']
            paths.extend([ck,direction])
        for seed in SEEDS:
            for arm in ('matched','balanced','blind'):
                ck=D/m/'fit'/str(seed)/(arm+'.pt')
                meta=read(ck.with_suffix('.json'))
                assert sha(ck)==meta['checkpoint'] and meta['design']==sha(D/'fit_design.json')
                paths.append(ck)
    result=dict(models=list(MODELS),seeds=list(SEEDS),previous_seeds=list(ORIGINAL),groups=[k for k,_ in groups()],
        choices={m:rule(m) for m in MODELS},models_frozen=read(D/'fit_design.json')['revisions'],
        prepared={str(p):sha(p) for p in paths},modes=list(MODES),bootstrap=dict(n=20000,groups=2026121410,seeds=2026121411))
    freeze(A/'lock.json',result)
    return sha(A/'lock.json')


def locked():
    config=read(A/'lock.json')
    for p,h in config['prepared'].items():
        assert sha(Path(p))==h,p
    assert config['choices']=={m:rule(m) for m in MODELS}
    assert config['groups']==[k for k,_ in groups()]
    return sha(A/'lock.json')

if __name__=='__main__':
    assert __debug__
    print('Frozen',configure(),locked(),{m:rule(m) for m in MODELS})
