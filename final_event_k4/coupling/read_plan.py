"""Exact evaluation inputs, predeclared intermediate arrays and manifest."""
from pathlib import Path

from pairing import ARMS,D,K,ORIGINAL,SEEDS,MODELS,PLAN,NUM,lock,read,sha,freeze

BRIDGE='404f228eca34010824da013b76922d917dff99d68394dd94695633194f02f2b4'
FORMS=('canonical','present','absent','direct')
REL=('original','edit','sham','center')
SCORE_FIELDS=('core','bridge','shift','control','coordinate')
INDEX={
    'full':'form, target, layout, logit',
    'policy':'arm, seed index, field',
    'core':'writer, target, layout, logit (one shared writer and four copies for blind)',
    'bridge':'writer, change (edit, sham), other-slot target, layout, logit',
    'coordinate':'writer (centered on threshold for archived only, raw for fresh)',
    'shift':'writer', 'control':'writer',
    'ref':'original seed index, field',
    'ref.core':'writer, condition (intact, edit, sham), target, layout, logit',
    'ref.read':'writer, condition, reader form (present, absent, direct), other-slot target, layout, logit',
    'ref.write':'writer form (present, absent), writer, target, layout, logit',
    'ref.coord':'writer form (canonical, present, absent), writer',
    'ref.ridge':'writer, condition (intact, edit, sham, center), other-slot target',
    'ref.hashes':'condition (intact, edit, sham, center), writer'
}

def prompts(clip):
    stems=clip['stems']
    assert len(stems)==len(set(stems))==4 and all(q.startswith('Can you hear ') and q.endswith('?') for q in stems)
    nouns=[q[13:-1] for q in stems]
    texts=[stems]+[[f'Is the following sound {f} in this recording: {n}?' for n in nouns]
                   for f in ('present','absent')]
    texts.append([f'Is the following sound present or absent in this recording: {n}?' for n in nouns])
    readers=[]
    for i,form in enumerate(texts):
        labels=('yes','no') if i<3 else ('present','absent')
        readers.append([[q+f'\nA. {labels[o]}\nB. {labels[1-o]}\nAnswer with only A or B.'
                         for o in (0,1)] for q in form])
    return texts[:3],readers

def verify_fits(model,design):
    root=D/model/'fit'
    info=read(root/'complete.json')
    assert info['design']==design and info['model']==model
    assert set(info['files'])=={f'{s}/{a}.json' for s in SEEDS for a in ARMS}
    init={}
    ids=set()
    for f,h in info['files'].items():
        report=root/f
        assert sha(report)==h
        r=read(report)
        arm,seed=r['arm'],r['seed']
        assert r['design']==design and r['model']==model and f==f'{seed}/{arm}.json'
        assert r['initial']==init.setdefault(seed,r['initial'])
        assert len(r['losses'])==384
        assert r['checkpoint']==sha(report.with_suffix('.pt'))
        assert r['audit']==sha(report.parent/(arm+'-train.json.gz'))
        ids.add(tuple(r['state'].values()))
    assert len(ids)==len(SEEDS)*len(ARMS)
    assert len({v['tokens'] for v in init.values()})==len(SEEDS)
    return sha(root/'complete.json')

def read_lock():
    assert sha(D/'PROTOCOL.md')==PLAN and sha(D/'BRIDGE.md')==BRIDGE
    mix=read(D/'mixtures.json')
    prompt={}
    for tag in NUM:
        for i,g in enumerate(mix[tag]):
            assert len(g['clips'])==8
            for clip in g['clips']:
                assert clip['tag']==tag and clip['group']==i
                data=prompts(clip)
                assert prompt.setdefault(f'{tag}-{i:02d}',data)==data
    scope=dict(protocol=PLAN,bridge=BRIDGE,fit=sha(D/'fit_design.json'),groups=NUM,
               forms=FORMS,fields=INDEX,prompts=prompt,
               scripts={f:sha(D/f) for f in ('read_plan.py','evaluate.py')})
    freeze(D/'read_design.json',scope)
    return sha(D/'read_design.json')

def score_lock():
    design=lock()
    info=dict(read=read_lock(),fits={m:verify_fits(m,design) for m in MODELS})
    freeze(D/'score_design.json',info)
    return sha(D/'score_design.json')

if __name__=='__main__':
    print(read_lock())
