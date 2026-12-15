"""Sensitivity to uploader names shared between independently sampled corpora.

This extra audit does not alter the original groups, thresholds or study decisions.
"""
import json,sys,os
from pathlib import Path
import numpy as np
from worker import A,D
from design import read,sha,save,MODELS,locked
from sources import freeze
from bounds import replay
import crowd_report as crowd
from crowd_design import stamp


def common():
    raw=read(A/'crowd.json')
    people={r['author'] for r in raw['recordings']}
    n=read(A/'sources.json')
    earlier=read(D/'sources.json')['FSD']
    old={r['uploader_hash'] for g in earlier for r in g}
    sets={k:{r['uploader_hash'] for g in rows for r in g} for k,rows in n.items()}
    def affected(groups):
        return [i for i,g in enumerate(groups) if any(r['uploader_hash'] in people for r in g)]
    fresh=set.union(*sets.values())
    result=dict(primary=locked(),human=stamp(),code=sha(Path(__file__)),previous=sha(D/'sources.json'),
        common_uploaders={k:len(s&people) for k,s in {**sets,'previous':old}.items()},
        exclude_fsd={k:affected(g) for k,g in n.items()},exclude_crowd={})
    swaps=raw['swaps']
    for which,users in [('new',fresh),('new_and_previous',fresh|old)]:
        hits={r['key'] for r in raw['recordings'] if r['key'] in swaps and r['author'] in users}
        result['exclude_crowd'][which]=sorted(hits|{swaps[k] for k in hits})
    return result


def fsd(m,config,removals):
    study=replay()
    selected=config['choices'][m]['method']
    dest=A/m
    summary=read(dest/'results.json')
    assert summary['observations']==sha(dest/'observations.npz') and summary['lock']==locked()
    out={}
    with np.load(dest/'observations.npz',allow_pickle=False) as z:
        for key,labels in summary['groups'].items():
            tag=key.split('_')[0]
            if tag not in removals:continue
            accepted=[int(name.split('-')[1]) not in removals[tag] for name in labels]
            assert sum(accepted)==len(labels)-len(removals[tag])
            draw=study.Draws(sum(accepted),config['bootstrap'])
            data={}
            for arm in ('matched',selected):
                data[arm]={metric:z[f'{key}/{arm}/{metric}'][accepted]
                           for metric in ('match_pair','redirect_pair','redirect')}
            table={arm:{k:draw.estimate(t) for k,t in values.items()} for arm,values in data.items()}
            diff={selected+'-matched':{k:draw.estimate(t-data['matched'][k]) for k,t in data[selected].items()}}
            checks={mode:study.decision(table,diff,selected,mode) for mode in ('groups','crossed')}
            out[key]=dict(n=sum(accepted),summary=table,contrasts=diff,tests=checks)
            print(m,key,sum(accepted),checks['groups'])
    return out


def natural(m,config,removals):
    raw=read(A/'crowd.json')
    policy=config['choices'][m]['method']
    estimates,_=crowd.observations(m,stamp(),raw,False)
    out={}
    for key,reject in removals.items():
        take=[r for r in raw['recordings'] if r['key'] in raw['swaps'] and r['key'] not in reject]
        assert len(take)==len(raw['swaps'])-len(reject)
        out[key]=crowd.subset(take,estimates,policy,config['bootstrap'],raw['swaps'])
        print(m,key,len(take),out[key]['tests'][policy]['groups'])
    return out


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    path=A/'overlap_plan.json'
    plan=common()
    freeze(path,plan)
    print('Common uploader hashes',plan['common_uploaders'],plan['exclude_fsd'],
          {k:len(v) for k,v in plan['exclude_crowd'].items()})
    if '--test' in sys.argv:
        config=read(A/'lock.json')
        for m in MODELS:
            result=dict(plan=sha(path),fsd=fsd(m,config,plan['exclude_fsd']),crowd=natural(m,config,plan['exclude_crowd']))
            save(A/m/'overlap.json',result)
