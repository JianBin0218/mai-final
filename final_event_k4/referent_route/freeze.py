import json, random, sys, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R=Path('final_event_k4')
D=R/'referent_route'
sys.path.insert(0,str((R/'opus_confirm').resolve()))
from encode import encode

def freeze(p, obj):
    if p.exists(): assert json.loads(p.read_text())==obj
    else:
        temp=p.with_suffix('.part')
        temp.write_text(json.dumps(obj,indent=2)+'\n')
        temp.replace(p)

def main():
    groups={}
    for line in (D/'dialogues.txt').read_text().splitlines():
        g,opening,*items=line.split('|')
        path=[]
        for it in items:
            code,q=it.split(' ',1)
            assert code in ('n+','o+','o+@','n+@','n-@','o-@')
            a=q.split(' ~ ')
            assert all(x.endswith('?') for x in a)
            path.append(dict(yes=a[0],no=a[-1],context=code.endswith('@'),role='old' if code[0]=='o' else 'new',invert=int(code[1]=='-')))
        groups.setdefault(int(g),[]).append((opening,path))
    clips=json.loads((D/'pool.json').read_text())
    rng=random.Random(712354)
    for g in sorted(groups):
        assert len(groups[g])==2
        rs=sorted((r for r in clips if r['group']==g),key=lambda r:r['id'])
        assert len(rs)==4
        order=[0,1,0,1];rng.shuffle(order)
        for c,j in zip(rs,order):
            c['writer'],c['turns']=groups[g][j]
            c['story']=f'{g}.{j}'
    assert len(clips)==len(groups)*4
    freeze(D/'manifest.json',clips)
    paths=[D/f for f in ('resolver.py','score.py','select_sources.py','freeze.py','protocol.txt','dialogues.txt','manifest.json','pool.json')]+[R/'cache/confirm/vocabulary.csv',R/'adaptive_route/weights.json',R/'adaptive_route/routing.py',R/'natural_dialog/score.py',R/'natural_dialog/common.py',R/'opus_dialog/evaluate.py']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    prior=json.loads((R/'natural_dialog/frozen.json').read_text())
    for p in hashes.keys() & prior.keys(): assert hashes[p]==prior[p]
    freeze(D/'frozen.json',hashes)
    with ThreadPoolExecutor(max_workers=3) as pool: freeze(D/'streams.json',dict(pool.map(encode, clips)))
    print(len(clips),'recordings;',sum(len(c['turns']) for c in clips),'turns',flush=True)
if __name__=='__main__': main()
