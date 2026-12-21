"""Pin the position screen and the fixed selection before inspecting new answers."""
from worker import A
from design import locked,MODELS,read,sha
from sources import freeze
from positions import SIZES,candidates,STRESS

PINS=['POSITIONS.md','positions.py','position_design.py','position_score.py','position_time.py',
      'position_decoder.py','position_report.py','test_positions.py','test_position_decoder.py',
      'reader.py','retention.py','retention_report.py','acoustic.py','memory.py']


def prepare():
    return dict(lock=locked(),programs={f:sha(A/f) for f in PINS},fixed=list(STRESS),
          models={m:dict(policy=read(A/'lock.json')['choices'][m]['method'],length=SIZES[m],
              candidates=candidates(SIZES[m])) for m in MODELS},eligibility='20*worst <= total')


def stamp():
    p=A/'position_plan.json'
    assert read(p)==prepare()
    return sha(p)


def tests(m):
    d=read(A/'position_lock.json')
    assert d['stamp']==stamp()
    selected=d[m]['winner']
    return list(STRESS)+([selected] if selected and selected not in (*STRESS,'full') else [])


if __name__=='__main__':
    freeze(A/'position_plan.json',prepare())
    print('Position plan',stamp())
