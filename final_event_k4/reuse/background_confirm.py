"""The rank extension is locked separately from the new encoding decision."""
import os
import sys
from background import A,N,ORDER,PLAN,stamp,old_questions,roster
from background_dev import screen,OUT
from design import read,sha
from sources import freeze
from reserve_streams import groups
from followup_design import LOCK as OTHER,specs,DRAWS

CHOICE=A/'background_choice.json'
CONFIRM=A/'background_confirm.json'
BANKSEED=2026121441
FILES=('BACKGROUND_TEST.md','background_confirm.py','background_report.py',
       'bank_resample.py','test_bank_resample.py')


def choose():
    x=read(OUT)
    assert x['plan']==stamp()
    ok,rates=screen(x['all64'])
    assert x['advance']==ok
    return dict(log=sha(OUT),advance=ok,means=rates)


def extra():
    labels={'repeat':set(),'novel':set()}
    for _,clips in groups():labels[clips[0]['tag']].update(clips[0]['stems'])
    assert len(labels['repeat'])==21 and labels['repeat']<=set(old_questions())
    assert len(labels['novel'])==35 and labels['novel'].isdisjoint(old_questions())
    assert labels['novel'].isdisjoint(roster()[1])
    return sorted(labels['novel'])


def design():
    if read(CHOICE)['advance'] is not True:
        raise RuntimeError('The earlier rank rule did not pass.')
    policy=specs()['qwen']['method']
    assert policy in ('frame','adaptive')
    methods=['frame','rewrite','opus']+(['adaptive'] if policy=='adaptive' else [])
    return dict(model='qwen',test=sha(OTHER),reference=stamp(),choice=sha(CHOICE),
        questions=extra(),methods=methods,N=N,order=ORDER,bootstrap=DRAWS,
        bank_seed=BANKSEED,files={k:sha(A/k) for k in FILES})


def lock():
    x=read(CONFIRM)
    assert x==design()
    return x,sha(CONFIRM)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--select' in sys.argv:freeze(CHOICE,choose())
    if '--freeze' in sys.argv:freeze(CONFIRM,design())
    print('Background test',lock()[1])
