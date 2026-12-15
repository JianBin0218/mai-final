"""Lock both the original short-answer retest and the separate 328-question decision."""
import os
import sys
from worker import A
from design import MODELS,SEEDS,sha,read
from sources import freeze
from reply_data import cohorts,verify,DATA,ANSWERS
from open_design import stamp
import field_design
import nat_protocol

PLAN=A/'reply_plan.json'
STEPS=('write','read','opus')
FILES=('REPLY.md','reply_data.py','reply_design.py','reply_score.py','reply_admit.py','reply_report.py',
       'test_reply.py','generate.py','open_data.py','open_score.py','open_report.py','open_design.py',
       'nat_protocol.py','nat_score.py','field_data.py','field_design.py','field_score.py','field_report.py',
       'adaptive.py','progressive.py','worker.py','packet_opus.py','same_encoder.py','followup_run.py')


def design():
    c,swap=cohorts()
    ids=sorted(c,key=lambda k:(-c[k]['duration'],k))
    return dict(files={p:sha(A/p) for p in FILES},inputs=sha(DATA),references=sha(ANSWERS),
                words=stamp(),natural=nat_protocol.tag(),binary=field_design.tag(),streams=verify(),
                swap=swap,order=ids,steps=list(STEPS),seeds=list(SEEDS),
                study=dict(recheck='c',reserved='f',additional='w',primary='fw'),
                bootstrap=dict(n=20000,groups=2026121512,seeds=2026121513),
                primary='adaptive',reader='direct',metric='any',retention=-5)


def tag():
    assert design()==read(PLAN)
    return sha(PLAN)


def folder(m,stage):
    assert m in MODELS and stage in STEPS
    return A/m/('reply_'+stage)


def job(m,stage,lock):
    assert stage in STEPS and m in MODELS
    base=field_design.location(m,'write')/'complete.json'
    assert read(base)['job']==field_design.job(m,'write',field_design.tag())
    meta=dict(model=m,stage=stage,plan=lock,field=sha(base),device=read(base)['gpu'])
    if stage=='read':
        p=folder(m,'write')/'complete.json'
        assert read(p)['job']==job(m,'write',lock)
        extra=nat_protocol.location(m,'write')/'complete.json'
        assert read(extra)['job']==nat_protocol.job(m,'write',nat_protocol.tag())
        meta.update(fresh=sha(p),retained=sha(extra))
    return meta


def cases(stage):
    assert stage in STEPS
    ids=read(PLAN)['order']
    if stage=='write':ids=[k for k in ids if k[0]!='c']
    assert len(ids)==(164 if stage=='write' else 362)
    return ids


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--freeze' in sys.argv:
        assert not PLAN.exists() and not any(folder(m,s).exists() for m in MODELS for s in STEPS)
        assert not (A/'reply_decision.json').exists()
        freeze(PLAN,design())
    print('Cross-format generation commitment',tag())
