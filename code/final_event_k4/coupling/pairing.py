"""Treatment assignment and pre-fit integrity checks, no model imports."""
import json
import random
import sys
from pathlib import Path
from collections import Counter,defaultdict
from sources import K,D,C,read,sha,freeze,save,digest,NUM

MODELS=('qwen','dasheng')
SEEDS=(17,23,41,53,67,79)
ORIGINAL=SEEDS[:3]
CROSS=('agree','balanced','oppose')
ARMS=('matched',*CROSS,'blind')
PLAN='7d07b07ff64d0f6fc6d0021f13a5761735e1465cdbb8bd2ba95d592c4d5d5ff4'

def schedule(seed,train):
    # Each question has each option order twice per quartet in each pass.
    rng=random.Random(seed)
    initial={}
    groups=defaultdict(list)
    for i,c in enumerate(train):
        groups[c['group']].append(i)
    orientations={}
    for g,indices in sorted(groups.items()):
        assert len(indices)==4 and len({tuple(train[i]['slots']) for i in indices})==4
        assert len({tuple(q['stem'] for q in train[i]['questions']) for i in indices})==1
        orientations[g]=rng.randrange(2)
        layouts=[rng.sample([0,0,1,1],4) for _ in range(4)]
        for j,i in enumerate(indices):
            initial[i]=[row[j] for row in layouts]
    result=[]
    for epoch in range(2):
        for i in rng.sample(range(len(train)),len(train)):
            c=train[i]
            bits=[int(q['yes']) for q in c['questions']]
            flip=orientations[c['group']]^epoch
            assigns={'balanced':[(j^2)^flip for j in range(4)],'matched':list(range(4)),
                     'blind':[0]*4}
            for policy,same in [('agree',True),('oppose',False)]:
                # Index by READER. Each entry says which memory it receives.
                assigns[policy]=[next(w for w in range(4) if w//2!=j//2 and
                    (bits[w]==bits[j])==same) for j in range(4)]
            result.append(dict(i=i,epoch=epoch,orders=[o^epoch for o in initial[i]],writer=assigns))
    return result

def check(schedule,train):
    assert len(schedule)==384 and len(train)==192
    pair={a:Counter() for a in CROSS}
    truths={a:Counter() for a in CROSS}
    counts=Counter()
    per_memory=defaultdict(list)
    per_reader=defaultdict(list)
    for index,s in enumerate(schedule):
        i=s['i']
        c=train[i]
        bits=[int(q['yes']) for q in c['questions']]
        counts[(i,index//192)]+=1
        assert index//192==s['epoch']
        assert s['writer']['matched']==[0,1,2,3] and s['writer']['blind']==[0]*4
        for j,o in enumerate(s['orders']):
            assert o in (0,1)
            per_reader[i,j].append(o)
        for a in CROSS:
            ids=s['writer'][a]
            assert sorted(ids)==[0,1,2,3]
            for j,w in enumerate(ids):
                assert j//2!=w//2
                if a!='balanced':
                    assert (bits[w]==bits[j])==(a=='agree')
                else:
                    per_memory[i,w].append(j)
                pair[a][c['group'],w,j,s['orders'][j]]+=1
                truths[a][bits[w],bits[j]]+=1
    assert len(counts)==384 and set(counts.values())=={1}
    assert len(per_reader)==768 and all(sorted(v)==[0,1] for v in per_reader.values())
    assert len(per_memory)==768 and all(set(v)=={w^2,w^3} for (i,w),v in per_memory.items())
    assert pair['agree']==pair['balanced']==pair['oppose']
    assert len(pair['agree'])==48*8*2 and set(pair['agree'].values())=={2}
    assert truths['agree']=={(0,0):768,(1,1):768}
    assert truths['oppose']=={(0,1):768,(1,0):768}
    assert truths['balanced']=={(x,y):384 for x in (0,1) for y in (0,1)}
    return {a:[[truths[a][x,y] for y in (0,1)] for x in (0,1)] for a in CROSS}

def archive_paths(model,seed):
    root=(K/'third_model'/str(seed)) if model=='dasheng' else (K if seed==17 else K/f'seed-{seed}')
    d=K/'decision_axis'/model/str(seed)
    r=K/('third_model/readout' if model=='dasheng' else 'query_transfer/single_clip')/str(seed)
    return root/'question.pt',d/'axis.pt',r/'decoder.npz'

def train_cohort():
    train=read(K/'clips.json')['train']
    waves=read(K/'waveform_sha256.json')['esc']
    assert all(sha(Path(c['path']))==waves[c['path']] for c in train)
    freeze(D/'training.json',train)
    return train

def lock():
    assert sha(D/'PROTOCOL.md')==PLAN
    train=train_cohort()
    plans={}
    for s in SEEDS:
        seq=schedule(s,train)
        totals=check(seq,train)
        plans[s]=dict(hist=totals,sequence=seq)
    freeze(D/'schedules.json',{str(s):v for s,v in plans.items()})
    inputs=[D/p for p in ('sources.json','exclusions.json','prior_pcm.json','mixtures.json',
        'training.json','schedules.json','sources.py','render.py','fetch.py','pairing.py','train.py')]
    inputs.extend(K/p for p in ('groups.json','clips.json','waveform_sha256.json','run.py',
        'cross_model/transfer.py','third_model/run_dasheng.py','repair/experiment.py'))
    inputs.extend(Path(f) for f in ('b2_mixtures.py','baseline.py','b3_latent.py'))
    for m in MODELS:
        for s in ORIGINAL:
            inputs.extend(archive_paths(m,s))
    frozen=dict(protocol=PLAN,inputs={str(f):sha(f) for f in inputs},arms=ARMS,seeds=SEEDS,models=MODELS,
                revisions=dict(qwen=read(K/'run.json')['model_revision'],
                               dasheng=read(K/'third_model/17/run.json')['revision']))
    freeze(D/'fit_design.json',frozen)
    return sha(D/'fit_design.json')

if __name__=='__main__':
    print('Verified six paired schedules and all frozen fit inputs.',lock())

