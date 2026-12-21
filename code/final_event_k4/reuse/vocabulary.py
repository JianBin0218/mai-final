"""Coverage, without scores, of tabulating all stems from writer training."""
import os
from worker import A,D
from design import read,save,sha,locked


def counts(texts,bank):
    common=set(texts)&bank
    return dict(questions=len(texts),covered=sum(q in bank for q in texts),distinct=len(set(texts)),
                distinct_covered=len(common),shared=sorted(common))


def audit():
    paths=[D/'training.json',A/'rendered.json',A/'crowd.json',A/'open_prompts.json']
    training,tests,crowd,words=map(read,paths)
    bank={r['stem'] for c in training for r in c['questions']}
    assert len(bank)==49
    coverage={}
    for name,groups in tests.items():
        # Every clip and question receives the same weight within its corpus.
        coverage[name]=counts([q for g in groups for c in g['clips'] for q in c['stems']],bank)
    human=crowd['recordings']
    assert all(words[c['key']]['initial']==c['stems'] for c in human)
    coverage['binary']=counts([q for c in human for q in c['stems']],bank)
    coverage['word']=counts([q for c in human for q in words[c['key']]['questions']],bank)
    assert coverage['familiar']['distinct_covered']==24 and coverage['unseen']['distinct_covered']==0
    for k,row in coverage.items():
        print(k,row['covered'],'/',row['questions'],'distinct',row['distinct_covered'],'/',row['distinct'])
    save(A/'vocabulary.json',dict(lock=locked(),inputs={p.name:sha(p) for p in paths},
        comparison='Literal question string before adding the answer layout. No text normalization.',
        denominator='question appearances on recordings, without replication across seeds or layouts',
        training=sorted(bank),bits_per_layout=len(bank),bytes_two_layouts=(len(bank)*2+7)//8,cohorts=coverage))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    audit()
