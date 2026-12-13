"""The external check has its own source inventory and lock."""
from sources import D,freeze,read,sha
from domestic_select import N,PROMPT,vid
from read_plan import score_lock

PLAN='d089f96a882eb8bed63d0690c732b5facd1ca9b41285e7b5159a6ae7ef3a530d'
SELECTION='c57e32f5bde0f02d5c66280869f96788d957b30ffeabc682dfcd84f7f5bf38cb'
GOLD=[[1,0,1],[1,0,0],[0,1,1],[0,1,0]]

def plan():
    assert sha(D/'DOMESTIC.md')==PLAN
    assert sha(D/'domestic_sources.json')==SELECTION
    m=read(D/'domestic_sources.json')
    seen=set(m['disjoint_prior'])
    assert len(m['groups'])==N
    for g in m['groups']:
        assert [c['bits'] for c in g]==GOLD
        assert len({tuple(c['stems']) for c in g})==1
        for c in g:
            assert vid(c['path'])==c['video'] and c['video'] not in seen
            assert ('Speech' in c['labels'])==bool(c['bits'][2])
            seen.add(c['video'])
            assert c['stems'][2]==PROMPT
    frozen=dict(protocol=PLAN,source=SELECTION,fit=sha(D/'fit_design.json'),
        inputs={k:sha(D/k) for k in ('domestic_plan.py','domestic_eval.py','domestic_select.py',
            'domestic_audio.py','domestic_audio.json','read_design.json')})
    freeze(D/'domestic_plan.json',frozen)
    return sha(D/'domestic_plan.json')

def domestic_lock():
    freeze(D/'domestic_lock.json',dict(study=score_lock(),domestic=plan()))
    return sha(D/'domestic_lock.json')

if __name__=='__main__':
    print('External recording plan',plan())
