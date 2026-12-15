"""Assemble new FSD50K candidates using annotation and file metadata only."""
import re,sys,json,collections
from pathlib import Path
from worker import A,C,D,K
from sources import MAP,FBASE,rows,sha,read,save,digest

# Names which have an exact or narrowly qualified counterpart in the writer training set.
EXTENDED={
    'Fixed-wing_aircraft_and_airplane':'airplane','Frog':'frog',
    'Waves_and_surf':'sea_waves','Train':'train','Computer_keyboard':'keyboard_typing',
    'Tick-tock':'clock_tick','Helicopter':'helicopter','Chirp_and_tweet':'chirping_birds',
    'Drip':'water_drops','Shatter':'glass_breaking','Knock':'door_wood_knock'}
REQUIRED={'Knock':'Door','Drip':'Water','Shatter':'Glass','Chirp_and_tweet':'Bird',
          'Tick-tock':'Clock'}
HELD={
    'Accordion':'an accordion','Bicycle_bell':'a bicycle bell','Burping_and_eructation':'someone burping',
    'Camera':'a camera','Chewing_and_mastication':'someone chewing','Coin_(dropping)':'coins dropping',
    'Crumpling_and_crinkling':'something crinkling','Cutlery_and_silverware':'cutlery clinking',
    'Cymbal':'a cymbal','Drill':'a drill','Drum':'a drum','Finger_snapping':'fingers snapping',
    'Gong':'a gong','Guitar':'a guitar','Harmonica':'a harmonica','Organ':'an organ playing',
    'Piano':'a piano','Printer':'a printer','Scissors':'scissors','Screaming':'someone screaming',
    'Singing':'someone singing','Skateboard':'a skateboard','Speech':'someone speaking',
    'Splash_and_splatter':'splashing','Tearing':'something tearing','Telephone':'a telephone',
    'Trumpet':'a trumpet','Whispering':'someone whispering','Zipper_(clothing)':'a zipper',
    'Harp':'a harp','Motorcycle':'a motorcycle','Tambourine':'a tambourine'}
VISIBLE={**MAP,**EXTENDED}


def inventory():
    e=read(D/'exclusions.json')
    tr=read(D/'training.json')
    stems={q['category']:q['stem'] for c in tr for q in c['questions']}
    assert set(VISIBLE.values())<=set(stems)
    assert not set(HELD)&set(VISIBLE)
    assert not set('Can you hear '+v+'?' for v in HELD.values())&set(stems.values())
    prior=read(D/'sources.json')
    f0=K/'cache/opus_confirm'
    f1=K/'cache/confirm'
    users={**read(f0/'dev_clips_info_FSD50K.json'),**read(f1/'eval_clips_info_FSD50K.json')}
    tree={'dev':read(f0/'tree.json'),'eval':{Path(r['path']).stem:[r['size'],r['lfs']['oid']]
                    for r in read(f1/'eval_files.json')}}
    ban=set(sum([e[k] for k in ('prior_esc','all_esc','clotho','urban','prior_fsd')],[]))
    ban.update(read(K/'query_transfer/urban/excluded_parents.json'))
    ban.update(r['id'] for groups in prior.values() for g in groups for r in g)
    blocked=set(e['blocked_user_hashes'])|{r['uploader_hash'] for g in prior['FSD'] for r in g}
    historic=sorted(f for f in K.glob('**/manifest.json') if f.relative_to(K).parts[0] not in ('cache','tmp','paper','reuse'))
    for p in historic:
        ban.update(i for i in re.findall(r'"(?:id|parent|src_file|fname|fsID)"\s*:\s*"?(\d+)"?',p.read_text()) if i in users)
    blocked.update(digest(users[i]['uploader'].casefold().encode()) for i in (ban&users.keys()) if users[i]['uploader'])
    inputs=[D/'sources.json',D/'exclusions.json',D/'training.json',K/'query_transfer/urban/excluded_parents.json',
           f0/'tree.json',f1/'eval_files.json',*historic]
    pools={'familiar':[],'unseen':[]}
    raw=[]
    for db,s in [(f0,'dev'),(f1,'eval')]:
        inputs.extend([db/(s+'.csv'),db/(s+'_clips_info_FSD50K.json')])
        for r in rows(db/(s+'.csv')):
            i=r['fname']
            u=users[i]['uploader']
            if i in ban or not u:continue
            uid=digest(u.casefold().encode())
            if uid in blocked:continue
            size,h=tree[s][i]
            seconds=(size-44)/88200
            if not .30<=seconds<=10.24:continue
            tags=set(r['labels'].split(','))
            entry=dict(id=i,partition=s,name=f'fsd-{i}.wav',uploader_hash=uid,
                   url=f'{FBASE}/{s}/{i}.wav',sha256=h,license=users[i]['license'],
                   tags=sorted(tags),bytes=size)
            raw.append(entry)
            if seconds>5:continue
            for cohort,mapping in [('familiar',VISIBLE),('unseen',HELD)]:
                present=set(mapping)&tags
                if len(present)!=1:continue
                label=next(iter(present))
                if label in REQUIRED and REQUIRED[label] not in tags:continue
                if cohort=='familiar':
                    target=mapping[label]
                    stem=stems[target]
                else:
                    if set(VISIBLE)&tags:continue
                    target=label
                    stem=f'Can you hear {mapping[label]}?'
                pools[cohort].append(dict(**entry,target=target,stem=stem,source_label=label))
    exclusions=dict(parent_ids=sorted(ban),uploader_hashes=sorted(blocked),inputs={str(p):sha(p) for p in inputs},
                    training_pairs=e['blocked_pair_list'])
    return pools,raw,exclusions


if __name__=='__main__':
    pools,raw,ex=inventory()
    for k,v in pools.items():
        print(k,len(v),len({x['uploader_hash'] for x in v}),collections.Counter(r['target'] for r in v))
    print('raw',len(raw),'unique',len({r['uploader_hash'] for r in raw}))
    print('excluded',len(ex['parent_ids']),len(ex['uploader_hashes']))
    from itertools import combinations
    pairs=collections.Counter(tuple(sorted(pair))for x in raw for pair in combinations(set(x['tags'])&set(HELD|VISIBLE),2))
    print('pairs',len(pairs),sum(pairs.values()),pairs.most_common(20))
