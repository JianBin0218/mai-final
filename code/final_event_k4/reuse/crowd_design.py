"""Lock the independent human-language check to the original policy and full list."""
import os
from worker import A,C
from design import read,sha,locked
from sources import freeze

def plan():
    c=read(A/'crowd.json')
    rows=c['recordings']
    selected=c['swaps']
    by={v['key']:v for v in rows}
    assert len(rows)==len(by)==473
    assert len(selected)==len({by[k]['author'] for k in selected})==198
    for k,v in selected.items():
        assert k!=v and selected[v]==k and sum(by[k]['bits'])==2
    for r in rows:
        assert len(set(r['stems']))==len(r['stems'])==len(r['bits'])==4
        assert r['bits']==[int(x>=2) for x in r['yes']]
        assert r['balanced']==(sum(r['bits'])==2)
    paths=('CROWD.md','crowd.json','crowd_data.py','crowd_design.py','crowd_score.py',
           'crowd_report.py','test_crowd.py')
    return dict(scripts={k:sha(A/k) for k in paths},primary=locked(),summary=c['summary'])


def stamp():
    assert read(A/'crowd_lock.json')==plan()
    return sha(A/'crowd_lock.json')

def packet(model,key):
    return C/'crowd'/model/(key+'.bin')

if __name__=='__main__':
    freeze(A/'crowd_lock.json',plan())
    print(stamp(),read(A/'crowd_lock.json')['summary'])
