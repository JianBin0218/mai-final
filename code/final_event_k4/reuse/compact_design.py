"""Pin the compact waveform controls and score code before any model evaluations."""
from worker import A
from design import sha,read,locked,MODELS
from sources import freeze

STAGES=('direct','rebind')
DIVISORS=(1,2,4,8)


def prepare():
    tag=locked()
    src=read(A/'compact.json')
    assert src['records']==2560 and src['job']['lock']==tag
    assert src['job']['divisors']==list(DIVISORS)
    assert set(src['groups'])=={f'familiar-{j:02d}' for j in range(80)}
    for key,entries in src['groups'].items():
        assert len(entries)==4
        for q in entries:
            assert set(q)==set(MODELS)
            for m in MODELS:
                assert set(q[m])==set(str(d) for d in DIVISORS)
                w=read(A/m/'frame_pca.json')['width']
                for k,obj in q[m].items():
                    assert int(k)*obj['size']==8*w and obj['frames']==164000
                    assert obj['lookahead']==104 and obj['parts']==171
    files={**src['job']['pins'],**{q:sha(A/q) for q in (
              'compact.json','compact_design.py','compact_score.py','compact_report.py',
              'controls_report.py','rates.py','retention.py','reader.py')}}
    assert all(sha(A/q)==h for q,h in files.items())
    return dict(lock=tag,files=files,read=list(STAGES),divisors=list(DIVISORS),
                policy={m:x['method'] for m,x in read(A/'lock.json')['choices'].items()},highlight=8)


def stamp():
    target=A/'compact_lock.json'
    assert prepare()==read(target)
    return sha(target)


if __name__=='__main__':
    freeze(A/'compact_lock.json',prepare())
    print('Reduced-rate replay',stamp())
