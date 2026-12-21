"""Pin the exact natural follow-up before any additional question inference."""
from worker import A
from design import MODELS,SEEDS,sha,read
from sources import freeze
from crowd_design import stamp
from nat_audio import rows,verify,SIZES
import os,sys

PLAN=A/'natural_plan.json'
CODES=('frame','uniform','adaptive')
STEPS=('write','read','opus')
PINS=('NATURAL.md','nat_audio.py','nat_protocol.py','nat_score.py','nat_report.py','test_natural.py',
      'adaptive.py','packet_opus.py','crowd_score.py','crowd_report.py','memory.py','reader.py',
      'score.py','acoustic.py','followup_run.py','worker.py')


def design():
    data,swap=rows()
    clips=sorted(data,key=lambda k:(-data[k]['duration'],k))
    sources=read(A/'followup_plan.json')
    choices={m:sources['models'][m]['reader'] for m in MODELS}
    assert choices=={'qwen':'rebind','dasheng':'direct'}
    return dict(official=stamp(),earlier=sha(A/'followup_plan.json'),policy=choices,
        inputs=clips,swap=swap,bootstrap=read(A/'lock.json')['bootstrap'],seeds=list(SEEDS),
        streams=verify(),sizes=SIZES,codes=list(CODES),stages=list(STEPS),
        programs={p:sha(A/p) for p in PINS})


def tag():
    assert read(PLAN)==design()
    return sha(PLAN)


def location(m,stage):
    assert stage in STEPS
    return A/m/('natural_'+stage)


def job(m,stage,lock):
    assert m in MODELS and stage in STEPS
    data=dict(model=m,stage=stage,plan=lock)
    if stage=='read':
        p=location(m,'write')/'complete.json'
        assert read(p)['job']==job(m,'write',lock)
        data['stored']=sha(p)
    return data


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--freeze' in sys.argv:
        assert not PLAN.exists() and not any(location(m,s).exists() for m in MODELS for s in STEPS)
        assert not read(A/'crowd_decision.json')['groups']
        freeze(PLAN,design())
    print('Human recording follow-up',tag())
