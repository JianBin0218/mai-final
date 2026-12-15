"""Use only the additional two human questions and their three official answers."""
import csv,hashlib,os
from collections import defaultdict,Counter
from worker import A,C
from sources import read,freeze,sha

def create():
    base=read(A/'crowd.json')
    source=C/'crowd/clotho_aqa_test.csv'
    assert hashlib.md5(source.read_bytes()).hexdigest()==base['official_md5'][source.name]
    answers=defaultdict(lambda:defaultdict(list))
    with source.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            answers[r['file_name']][r['QuestionText'].strip()].append(r['answer'].strip())
    prompts={}
    refs={}
    for r in base['recordings']:
        k=r['key']
        record=answers[r['file']]
        assert len(record)==6 and all(len(v)==3 for v in record.values())
        binary=[text for text,v in record.items() if {u.lower() for u in v}<={'yes','no'}]
        other=[text for text in record if text not in binary]
        assert binary==r['stems'] and len(other)==2 and all(other)
        prompts[k]=dict(initial=binary,questions=other,source=r['wave'],path=r['path'],duration=r['duration'],
                     other=base['swaps'].get(k))
        refs[k]=[record[t] for t in other]
    assert len(prompts)==len(refs)==len(answers)==473
    freeze(A/'open_prompts.json',prompts)
    freeze(A/'open_references.json',dict(official=sha(source),license=base['license'],answers=refs))
    print(len(prompts),'files,',len(refs)*2,'questions, distinct strings',
          dict(Counter(len({s.casefold() for s in v}) for row in refs.values() for v in row)))

if __name__=='__main__':create()
