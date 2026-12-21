"""Select FSD quartets and unaltered DESED triads before hearing any held-out recording."""
import collections, csv, itertools, random, json
from pathlib import Path
from worker import A,K,C,D
from sources import digest,freeze,read,sha,save
from inventory import inventory
from domestic_audio import LABEL_SHA
from domestic_select import vid

SEED=2026121401
SIZES={'familiar':80,'unseen':64}
MUSIC={'Gong','Cymbal','Drum','Trumpet','Harmonica','Organ','Accordion','Harp','Guitar','Piano','Tambourine'}
VOICE={'Whispering','Singing','Screaming','Speech'}


def choose(rows,bad,used,size,seed):
    rng=random.Random(seed)
    slots=collections.defaultdict(list)
    for r in sorted(rows,key=lambda x:x['id']):
        slots[r['target']].append(r)
    for v in slots.values():rng.shuffle(v)
    count=collections.Counter()
    occupied=set(used)
    out=[]
    for step in range(size):
        for k in slots:
            slots[k]=[r for r in slots[k] if r['uploader_hash'] not in occupied]
        priorities={k:(count[k],rng.random()) for k in slots if slots[k]}
        order=sorted(priorities,key=priorities.get)
        for a,b,c,d in itertools.permutations(order,4):
            if any(tuple(sorted((i,j))) in bad for i in (a,b) for j in (c,d)):continue
            # Keep adjacent semantic alternatives from being obvious paraphrases.
            if any({x,y}<=VOICE or {x,y}<=MUSIC for x,y in [(a,b),(c,d)]): continue
            if {'Speech','Whispering'}<={a,b,c,d}:continue
            group=[]
            for k in (a,b,c,d):
                item=next((r for r in slots[k] if r['uploader_hash'] not in {s['uploader_hash'] for s in group}),None)
                if item is None:break
                group.append(item)
            if len(group)==4:break
        else:return None
        if rng.randrange(2): group=group[2:]+group[:2]
        occupied.update(r['uploader_hash'] for r in group)
        count.update(r['target'] for r in group)
        out.append(group)
    assert len(occupied)==len(used)+4*size
    return out


def natural():
    meta=read(D/'domestic_sources.json')
    history=set(meta['disjoint_prior'])|{x['video'] for group in meta['groups'] for x in group}
    assert len(history)==len(meta['disjoint_prior'])+128
    source=K/'cache/repair_fresh/public.tsv'
    assert sha(source)==LABEL_SHA
    stems={**read(K/'polarity_transfer/stems.json'),'Speech':'Can you hear someone speaking?'}
    labels=collections.defaultdict(set)
    with source.open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            labels[r['filename']].add(r['event_label'])
    by_label=collections.defaultdict(list)
    for name,labs in sorted(labels.items()):
        video=vid(name)
        if video in history or len(labs)!=1:continue
        assert video
        label=next(iter(labs))
        by_label[label].append(dict(video=video,name=name,label=label,stem=stems[label]))
    rng=random.Random(SEED+2000)
    for items in by_label.values():rng.shuffle(items)
    selected=[]
    used=set()
    for i in range(48):
        for k in by_label:by_label[k]=[r for r in by_label[k] if r['video'] not in used]
        keys=sorted([k for k in by_label if by_label[k]],key=lambda k:(-len(by_label[k]),rng.random()))
        group=[]
        for k in keys:
            r=next((r for r in by_label[k] if r['video'] not in used), None)
            if r is not None:
                used.add(r['video'])
                group.append(r)
            if len(group)==3:break
        assert len(group)==3,(i,keys)
        rng.shuffle(group)
        selected.append(group)
    assert len(used)==144 and not (used&history)
    return selected


def allocate():
    pools,_,ex=inventory()
    sources={}
    used=set()
    ex['selection']={}
    for i,(cohort,n) in enumerate(SIZES.items()):
        choices=pools[cohort]
        bad={tuple(r) for r in ex['training_pairs']}
        for j in range(300):
            seed=SEED+1000*i+j
            groups=choose(choices,bad,used,n,seed)
            if groups is not None:break
        else:raise RuntimeError('allocation failed')
        sources[cohort]=groups
        used.update(r['uploader_hash'] for g in groups for r in g)
        ex['selection'][cohort]=dict(seed=seed,rows=len(choices),
            unique=len({x['uploader_hash'] for x in choices}),sha=digest(json.dumps(choices,sort_keys=True).encode()))
        print(cohort,seed,len(groups),collections.Counter(r['target'] for g in groups for r in g),flush=True)
    assert len(used)==4*sum(SIZES.values())
    natural_groups=natural()
    print('DESED',len(natural_groups),collections.Counter(r['label'] for g in natural_groups for r in g))
    return sources,natural_groups,ex


if __name__=='__main__':
    import sys
    sources,triads,ex=allocate()
    if '--freeze' in sys.argv:
        freeze(A/'sources.json',sources)
        freeze(A/'triads.json',triads)
        freeze(A/'exclusions.json',ex)
