"""Secondary low-rate decision. The previous full-size policy and selections are immutable."""
from worker import A
from design import sha,read,locked,MODELS
from sources import freeze

PINS=['FACTOR.md','factor_design.py','factor_score.py','factor_report.py','factor.py','test_factor.py',
      'reader.py','acoustic.py','memory.py','integrity.py','metrics.py','rates.py','retention.py',
      'retention_report.py','controls_report.py','compact_report.py','choose_record.py','selector_evidence.py']
CHOICES=['frame_8','factor_8','frame_4','factor_4','frame_2','factor_2','frame_1']
EXTRA=['factor_8','factor_4','factor_2','pool_8']


def profile(m):
    rule=read(A/'lock.json')['choices'][m]['method']
    old=read(A/'budget_lock.json')[m]
    c=old['table'][rule+'_8']['counts']
    fixed='frame_8' if 20*c['worst']<=c['total'] else 'factor_8'
    assert fixed==dict(qwen='factor_8',dasheng='frame_8')[m]
    return dict(rule=rule,small=fixed,previous=old['choices']['worst'])


def plan():
    return dict(lock=locked(),budget=sha(A/'budget_lock.json'),compact=sha(A/'compact_lock.json'),
                choices=CHOICES,extra=EXTRA,models={m:profile(m) for m in MODELS},
                files={p:sha(A/p) for p in PINS})


def stamp():
    src=A/'factor_plan.json'
    assert read(src)==plan()
    return sha(src)


def requests(m,stage):
    if stage in ('dev','familiar'):return list(EXTRA)
    assert stage=='unseen'
    selection=read(A/'factor_lock.json')
    assert selection['stamp']==sha(A/'factor_plan.json')
    names=['frame_8','factor_8']
    for key in [selection[m]['winner'],'frame_'+profile(m)['previous'].split('_')[1]]:
        if key and key not in [*names,'frame_1']:names.append(key)
    return names


if __name__=='__main__':
    freeze(A/'factor_plan.json',plan())
    print('Factor plan',stamp())
