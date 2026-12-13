"""Reconstruct the eligible pool from pinned metadata and project exclusions.

All choices below use identifiers, labels, file size, and recorded provenance only.
The release contains the selected manifest and URL/integrity information, so
rendering it does not require the project's pre-existing local data inventories.
"""
import csv
import hashlib
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

K=Path('final_event_k4')
D=K/'coupling'
C=K/'cache/coupling'
OLD=Path('/tmp2/b12902071/m_final')
FS='ccf1acaff12f3f4a4c10052dddafbb6d22152c9b'
ESC='33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6'
FBASE=f'https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/{FS}/clips'
EBASE=f'https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC}/audio'
MAP=dict(Bark='dog',Meow='cat',Breathing='breathing',Clapping='clapping',
    Church_bell='church_bells',Cough='coughing',Walk_and_footsteps='footsteps',
    Sneeze='sneezing',Fireworks='fireworks',Siren='siren',Thunder='thunderstorm',
    Laughter='laughing',Crow='crow',Toilet_flush='toilet_flush',Engine='engine',
    Cricket='crickets',Rain='rain',Wind='wind',
    Vehicle_horn_and_car_horn_and_honking='car_horn')
NUM={'FSD':64,'ESC':16}
SELECTION_SEED=2026121201

def read(p):
    return json.loads(p.read_text())

def digest(b):
    return hashlib.sha256(b).hexdigest()

def sha(p):
    return digest(p.read_bytes())

def save(p,obj):
    part=p.with_suffix('.part')
    part.write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    part.replace(p)

def freeze(p,obj):
    if p.exists():
        if read(p)!=json.loads(json.dumps(obj)):
            raise RuntimeError(f'Frozen input changed: {p}')
    else:
        save(p,obj)

def rows(p):
    with p.open(encoding='latin1') as f:
        return list(csv.DictReader(f))

def blocked_pairs():
    bad=set()
    for group in read(K/'groups.json')['train']:
        names=[c['category'] for c in group]
        for a in names[:2]:
            for b in names[2:]:
                bad.add(tuple(sorted((a,b))))
    return bad

def inventory():
    root=K/'query_transfer/urban'
    dev,ev=K/'cache/opus_confirm',K/'cache/confirm'
    escfile=OLD/'data/esc50.csv'
    assert sha(escfile)=='ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246'
    escdata=rows(escfile)
    assert len(escdata)==2000
    escgit=read(C/'esc-tree.json')
    assert escgit['sha']==ESC and not escgit['truncated']
    blobs={Path(o['path']).name:o['sha'] for o in escgit['tree'] if o['path'].endswith('.wav')}
    assert len(blobs)==len(escdata)
    clotho=sorted((OLD/'final_pair_pilot/sources').glob('clotho_metadata*.csv'))
    cid={r['sound_id'] for f in clotho for r in rows(f)}
    assert len(cid)==5905
    urban={r['fsID'] for r in rows(root/'metadata.csv')}
    pre=read(K/'split_exclusions.json')
    train=read(K/'clips.json')['train']
    stems={q['category']:q['stem'] for c in train for q in c['questions']}
    assert len(stems)==49
    oldids=set(pre['known_prior_parent_ids'])|set(pre['development_parent_ids'])
    oldids.update(c['src_file'] for gs in read(K/'groups.json').values() for g in gs for c in g)
    oldids.update(f.name.split('-')[1] for r in (OLD,K) for f in r.rglob('[1-5]-[0-9]*-[A-Z]-*.wav'))
    users={**read(dev/'dev_clips_info_FSD50K.json'),**read(ev/'eval_clips_info_FSD50K.json')}
    fsids={f.stem for f in (K/'cache').glob('**/[0-9]*.wav')
           if f.stem in users and C not in f.parents}
    manifests=sorted(p for p in K.glob('*/manifest.json') if p.parent!=D)
    for p in manifests:
        fsids.update(i for i in re.findall(r'"id":\s*"(\d+)"',p.read_text()) if i in users)
    blocked={users[i]['uploader'] for i in fsids}
    escban=oldids|cid|urban|fsids
    fsdban={r['src_file'] for r in escdata}|escban|set(read(root/'excluded_parents.json'))
    # Also avoid overlap with known uploaders for ESC clips indexed by FSD.
    blocked.update(users[i]['uploader'] for i in users.keys() & {r['src_file'] for r in escdata})
    umeta={'FSD':[],'ESC':[]}
    for r in escdata:
        i=r['src_file']
        if i in escban or r['category'] not in stems:
            continue
        name=r['filename']
        umeta['ESC'].append(dict(id=i,target=r['category'],fold=r['fold'],name=name,
                   url=EBASE+'/'+name,blob=blobs[name],stem=stems[r['category']]))
    tree={'dev':read(dev/'tree.json'),'eval':{Path(r['path']).stem:[r['size'],r['lfs']['oid']]
                    for r in read(ev/'eval_files.json')}}
    files=[K/'groups.json',K/'clips.json',K/'split_exclusions.json',root/'metadata.csv',
           root/'excluded_parents.json',dev/'tree.json',ev/'eval_files.json',*manifests]
    for db,sub in [(dev,'dev'),(ev,'eval')]:
        files.extend([db/(sub+'.csv'),db/(sub+'_clips_info_FSD50K.json')])
        for r in rows(db/(sub+'.csv')):
            i=r['fname']
            u=users[i]['uploader']
            if i in fsdban or not u or u in blocked:
                continue
            n,s=tree[sub][i]
            if not 1.51<=(n-44)/88200<=4.99:
                continue
            present=set(MAP)&set(r['labels'].split(','))
            if len(present)!=1:
                continue
            label=next(iter(present))
            target=MAP[label]
            umeta['FSD'].append(dict(id=i,target=target,stem=stems[target],source_label=label,
                partition=sub,name=f'fsd-{i}.wav',uploader_hash=digest(u.casefold().encode()),
                url=f'{FBASE}/{sub}/{i}.wav',sha256=s,license=users[i]['license']))
    def hids(a):
        return digest('\n'.join(sorted(a)).encode())
    exclusion=dict(prior_esc=sorted(oldids),clotho=sorted(cid),urban=sorted(urban),
        prior_fsd=sorted(fsids),all_esc=sorted({r['src_file'] for r in escdata}),
        blocked_user_hashes=sorted(digest(u.casefold().encode()) for u in blocked if u),
        blocked_pair_list=sorted(map(list,blocked_pairs())),
        inputs={str(f):sha(f) for f in files},clotho_files={p.name:sha(p) for p in clotho},
        esc_metadata=sha(escfile),esc_tree=hids(k+'='+v for k,v in blobs.items()),
        pool={s:dict(rows=len(v),unique=len({r.get('uploader_hash',r['id']) for r in v}),
            hash=digest(json.dumps(v,sort_keys=True).encode())) for s,v in umeta.items()})
    return umeta,exclusion

def select(pool, tag, seed):
    rng=random.Random(seed)
    bad=blocked_pairs()
    slots=defaultdict(list)
    for r in sorted(pool,key=lambda r:r['name']):
        slots[r['target']].append(r)
    for v in slots.values():
        rng.shuffle(v)
    def owner(r):
        return r.get('uploader_hash',r['id'])
    out=[]
    used=set()
    freq=Counter()
    for g in range(NUM[tag]):
        for k in slots:
            slots[k]=[r for r in slots[k] if owner(r) not in used]
        # A quartet must avoid every writer-reader category pair used in training.
        # Rare ESC categories need no coverage weighting as nearly all parents are used.
        counts={k:len({owner(r) for r in v}) for k,v in slots.items() if v}
        priorities={k:(freq[k] if tag=='FSD' else -counts[k],rng.random()) for k in counts}
        order=sorted(counts,key=priorities.get)
        for a,b,c,d in itertools.permutations(order,4):
            if any(tuple(sorted((i,j))) in bad for i in (a,b) for j in (c,d)):
                continue
            grp=[]
            for k in [a,b,c,d]:
                sample=next((r for r in slots[k] if owner(r) not in {owner(s) for s in grp}),None)
                if sample is None: break
                grp.append(sample)
            if len(grp)==4: break
        else:
            return None
        if rng.randrange(2):
            grp=grp[2:]+grp[:2]
        used.update(owner(r) for r in grp)
        freq.update(r['target'] for r in grp)
        out.append(grp)
    assert len(used)==4*NUM[tag]
    return out

def main():
    pool,e=inventory()
    for tag,items in pool.items():
        block=set(e['blocked_user_hashes'])
        pool[tag]=[r for r in items if r.get('uploader_hash','-') not in block]
    sources={}
    for tag in NUM:
        for j in range(500):
            s=SELECTION_SEED+j
            out=select(pool[tag],tag,s)
            if out:
                sources[tag]=out
                print(tag,e['pool'][tag],s,len(out),Counter(r['target'] for grp in out for r in grp))
                e['pool'][tag]['selection_seed']=s
                break
        else:
            raise ValueError('Could not fill the fixed design')
    assert len({r['id'] for groups in sources.values() for g in groups for r in g})==4*sum(NUM.values())
    freeze(D/'exclusions.json',e)
    freeze(D/'sources.json',sources)
    print('Frozen manifests',sha(D/'exclusions.json'),sha(D/'sources.json'))

if __name__=='__main__':
    main()
