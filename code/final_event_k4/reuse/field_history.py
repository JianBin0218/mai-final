"""Snapshot the local historical filenames and PCM digests before the independent check.

There is no need for the old WAV tree to replay the resulting frozen exclusions.
"""
import csv
import json
import os
from pathlib import Path

from worker import A
from field_data import key,source_csv,ROOT,OLD,read,freeze,digest,sha,HISTORY
from reserve_audio import prior


def inventory():
    def names(v):
        if isinstance(v,str):
            if v.casefold().endswith('.wav'):yield key(Path(v).name)
        elif isinstance(v,list):
            for t in v:yield from names(t)
        elif isinstance(v,dict):
            for k,x in v.items():
                yield from names(k)
                yield from names(x)
    labels={key(r['file_name']) for r in source_csv('metadata')}
    assert len(labels)==1988  # three punctuation collisions are conservatively grouped
    past=dict(selected={key(p.name) for p in OLD.glob('*.wav')},
        validation={key(v['file_name']) for v in source_csv('val')},
        official_test={key(v['file']) for v in read(A/'crowd.json')['recordings']},
        capacity=set(names(read(Path('phase2/a-natural-capacity-v1/pairs.json')))),
        earlier_questions={key(r[1]) for r in read(OLD.parent.parent/'acoustic_memory_1202/items.json')})
    earlier=set()
    used={}
    for p in sorted(Path('phase2').rglob('*')):
        if p.suffix.lower() not in ('.csv','.json','.jsonl'):continue
        if p.suffix=='.csv':
            with p.open(encoding='utf-8-sig',newline='') as f:values=list(csv.reader(f))
        elif p.suffix=='.jsonl':values=[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        else:values=read(p)
        found=set(names(values))&labels
        if found:
            earlier.update(found)
            used[str(p)]=sha(p)
    past['phase_two']=earlier
    assert len(list(OLD.glob('*.wav')))==260 and len(read(A/'crowd.json')['recordings'])==473
    assert len(past['capacity'])>=336
    return dict(old={n:sorted(v) for n,v in past.items()},reports=used)


def main():
    v=inventory()
    print('Historical file lists',[(k,len(x)) for k,x in v['old'].items()],flush=True)
    known=prior()
    evidence=read(A/'reserve_waves.json')
    assert len(known)==evidence['history']['previous']
    known.update(x['pcm'] for seq in evidence['parts'].values() for g in seq for x in g['sources'])
    assert len(known)==evidence['history']['previous']+evidence['history']['distinct']
    freeze(HISTORY,dict(**v,pcm=sorted(known),program=sha(A/'field_history.py'),
                        inventory=sha(A/'exclusions.json'),reserve=sha(A/'reserve_waves.json')))
    print('Historical PCM fingerprints',len(known),sha(HISTORY))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
