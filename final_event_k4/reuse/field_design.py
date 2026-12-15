"""Independent validation of the unchanged complete policy on human questions."""
from worker import A
from design import read,sha,MODELS,SEEDS,freeze
from field_data import verify,rows,SIZES
from crowd_design import stamp
from suffix_report import verify as prior
import os
import sys

PLAN=A/'field_plan.json'
CODES=('frame','half','adaptive')
STEPS=('write','read','opus')
PINS=('FIELD.md','field_data.py','field_design.py','field_history.py','field_score.py',
      'field_report.py','test_field.py','adaptive.py','packet_opus.py','progressive.py','nat_audio.py',
      'nat_score.py','nat_report.py','followup_run.py','worker.py','suffix.py','suffix_report.py',
      'field_history.json','field.json','reserve.json','reserve_waves.json','followup_plan.json',
      'suffix_plan.json')


def design():
    data,swap=rows()
    clips=sorted(data,key=lambda k:(-data[k]['duration'],k))
    source=read(A/'followup_plan.json')
    choices={m:source['models'][m]['reader'] for m in MODELS}
    assert choices=={'qwen':'rebind','dasheng':'direct'}
    registered=prior(False)
    thresholds={m:registered['models'][m]['threshold'] for m in MODELS}
    assert thresholds=={'qwen':3.125,'dasheng':1.375}
    assert SIZES==registered['lengths']
    return dict(official=stamp(),policy=choices,threshold=thresholds,limits=registered['limits'],
        inputs=clips,swap=swap,bootstrap=dict(n=20000,groups=2026121507,seeds=2026121508),
        seeds=list(SEEDS),streams=verify(),sizes=SIZES,codes=list(CODES),stages=list(STEPS),
        programs={p:sha(A/p) for p in PINS})


def tag():
    assert read(PLAN)==design()
    return sha(PLAN)


def location(m,stage):
    assert stage in STEPS and m in MODELS
    return A/m/('field_'+stage)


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
        assert not (A/'field_decision.json').exists()
        prior(True)
        freeze(PLAN,design())
    print('Independent natural retrieval plan',tag())
