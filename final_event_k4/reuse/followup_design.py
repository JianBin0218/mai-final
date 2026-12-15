"""Seal the two reserve cohorts, the earlier gate and both sides of the comparison."""
from pathlib import Path
import sys
import os
from worker import A,C,D
from design import MODELS,SEEDS,read,sha,locked
from sources import freeze
from reserve_streams import validate,groups,SIZES
from reserve_audio import PARTS

PILOT=A/'followup_choice.json'
LOCK=A/'followup_plan.json'
CALIBRATION=A/'background_choice.json'
ACTIVATION=A/'reserve_activation.json'
TIME=2026121439
DRAWS=dict(n=20000,groups=2026121437,seeds=2026121438)
STAGES=('write','read','opus')
FILES=('background_check.py','PAIR_RECOVERY.md','pair_recovery.py','test_pair_recovery.py','ACTIVATION.md','reserve_audio.py','reserve_streams.py','FOLLOWUP.md','RESERVE.md','ADAPTIVE.md',
       'adaptive.py','test_adaptive.py','adaptive_report.py','adaptive_pilot.py','packet_opus.py',
       'followup_design.py','followup_run.py','followup_report.py','followup_time.py',
       'test_followup.py','latency.py','latency_report.py','controls_report.py','integrity.py',
       'reserve.json','reserve_waves.json','reserve_streams.json')


def selection():
    out={}
    for m in MODELS:
        p=A/m/'adaptive_development.json'
        obj=read(p)
        assert obj['manifest']==sha(A/m/'adaptive_dev/complete.json') and obj['n']==16
        rate={k:v['match_pair']['mean'] for k,v in obj['summary'].items()}
        use=rate['adaptive']>rate['frame'] and rate['adaptive']>=rate['matched']-5.
        assert use==obj['expand']
        out[m]=dict(codec='adaptive' if use else 'frame',reader=read(A/'lock.json')['choices'][m]['method'],
            rate=rate,log=sha(p))
    return out


def keys(codec):
    return ('frame','uniform','adaptive') if codec=='adaptive' else ('frame',)


def route(p,r):
    assert set(p)==set(MODELS) and type(r['advance']) is bool
    assert all(v['codec'] in ('frame','adaptive') for v in p.values())
    models={m:p[m]['codec']=='adaptive' for m in MODELS}
    a=any(models.values())
    b=r['advance']
    branch=('both' if b else 'encoder') if a else ('reference' if b else 'stop')
    return dict(branch=branch,adaptive=models,reference=b)


def decision_record():
    return dict(**route(read(PILOT),read(CALIBRATION)),pilot=sha(PILOT),calibration=sha(CALIBRATION),
                protocol=sha(A/'ACTIVATION.md'))


def check_gates(original=False):
    status=read(ACTIVATION)
    assert status==decision_record()
    if original:
        from background_confirm import choose
        assert selection()==read(PILOT) and choose()==read(CALIBRATION)
    return status


def specs():
    status=check_gates()
    if status['branch']=='stop':
        raise RuntimeError('No eligible method. The reserved sets must remain unused.')
    p=read(PILOT)
    out={}
    for m in MODELS:
        v=p[m]
        assert v['reader']=={'qwen':'rebind','dasheng':'direct'}[m]
        out[m]=dict(method=v['codec'],reader=v['reader'],features=list(keys(v['codec'])),
              size=SIZES[m],frames={'qwen':256,'dasheng':51}[m],initial=m=='qwen' and v['codec']=='adaptive')
    return out


def design():
    return dict(primary=locked(),activation=sha(ACTIVATION),pilot=sha(PILOT),streams=validate(),stages=list(STAGES),
          conditions=PARTS,models=specs(),writers=list(SEEDS),bootstrap=DRAWS,
          time_seed=TIME,files={k:sha(A/k) for k in FILES})


def stamp():
    assert read(LOCK)==design()
    from background_confirm import CONFIRM,lock
    if check_gates()['reference']:lock()
    else:assert not CONFIRM.exists()
    return sha(LOCK)


def location(m,stage):
    return A/m/('reserve_'+stage)


def packet(m,method,key,j):
    return C/'reserve/features'/m/method/f'{key}-{j}.bin'


def job(m,stage,tag):
    assert stage in STAGES
    out=dict(model=m,stage=stage,plan=tag,config=specs()[m])
    if stage=='read':
        ref=location(m,'write')/'complete.json'
        assert read(ref)['job']==job(m,'write',tag)
        out['write_manifest']=sha(ref)
    return out


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--select' in sys.argv:
        from background_confirm import choose
        freeze(PILOT,selection())
        freeze(CALIBRATION,choose())
        freeze(ACTIVATION,decision_record())
    status=check_gates('--original' in sys.argv)
    print('Activation',status)
    if '--freeze' in sys.argv:
        freeze(LOCK,design())
        if status['reference']:
            from background_confirm import CONFIRM,design as rank_design
            freeze(CONFIRM,rank_design())
    if LOCK.is_file():print('Follow-up',stamp(),specs())
    elif status['branch']=='stop':
        assert not (A/'background_confirm.json').exists()
    elif '--select' not in sys.argv:raise RuntimeError('No frozen test.')
