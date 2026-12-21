"""Archive-only validation of the source and method choices, using no new test outcomes."""
import collections,contextlib,hashlib,json,os,sys,re
from pathlib import Path
from worker import A,K,D
from design import locked,groups,MODELS,read,sha,save
from sources import digest
from crowd_design import stamp as human_stamp
from family_design import stamp as family_stamp
from calibration import offsets
import pilot_report,dev_report,potential


def rerun_selection():
    # Compute exact values in memory so that the hashed inputs cannot be replaced.
    checked=[]
    def expect(path,obj):
        assert json.loads(json.dumps(obj,allow_nan=False))==read(path),path
        checked.append(path)
    for module in (pilot_report,dev_report,potential):module.save=expect
    potential.main()
    for model in MODELS:
        pilot_report.report(model)
        dev_report.main(model)
    assert len(set(checked))==5
    return {str(p.resolve().relative_to(Path.cwd())):sha(p) for p in checked}


def sources():
    for ln in (A/'selection.sha256').read_text().splitlines():
        expected,p=ln.split()
        assert sha(Path(p))==expected
    data=read(A/'sources.json')
    selected=read(A/'rendered.json')
    rules=read(A/'exclusions.json')
    training=read(D/'training.json')
    stems={q['stem'] for x in training for q in x['questions']}
    topics={q['category'] for x in training for q in x['questions']}
    assert len(training)==192 and len(topics)==49
    seen_pairs=set()
    for x in training:
        a,b,c,d=[s['category'] for s in x['questions']]
        seen_pairs.update(tuple(sorted((i,j))) for i in [a,b] for j in [c,d])
    forbidden=set(map(tuple,rules['training_pairs']))
    assert seen_pairs<=forbidden
    people=set()
    files=set()
    audio=set()
    forms=set()
    counts={}
    for name,total,categories in [('familiar',80,24),('unseen',64,32)]:
        assert len(data[name])==len(selected[name])==total
        target=collections.Counter()
        for idx,(group,sound) in enumerate(zip(data[name],selected[name])):
            assert len({e['target'] for e in group})==4
            assert idx==sound['index']
            for a in group[:2]:
                for b in group[2:]:
                    assert tuple(sorted([a['target'],b['target']])) not in forbidden
            for e,s in zip(group,sound['sources']):
                assert e['id'] not in files and e['uploader_hash'] not in people
                assert e['sha256']==s['sha256'] and e['source_label'] in e['tags']
                assert .299<=s['frames']/44100<=5
                files.add(e['id'])
                people.add(e['uploader_hash'])
                audio.add(s['pcm'])
                assert (e['stem'] in stems)==(name=='familiar')
                assert (e['target'] in topics)==(name=='familiar')
                target[e['target']]+=1
            assert len(sound['clips'])==8
            for i,c in enumerate(sound['clips']):
                assert c['stems']==[e['stem'] for e in group] and c['group']==idx
                assert c['timing']==('seq','overlap')[i%2]
                pos=[i//4,2+i//2%2]
                assert c['slots']==pos and c['bits']==[int(k in pos) for k in range(4)]
                forms.add(c['wave'])
        assert len(target)==categories and sum(target.values())==total*4
        counts[name]=dict(target)
    assert len(files)==len(people)==len(audio)==576
    assert not files.intersection(rules['parent_ids']) and not people.intersection(rules['uploader_hashes'])
    domestic=read(A/'triads.json')
    assert len(domestic)==len(selected['home'])==48
    old=read(D/'domestic_sources.json')
    prior=set(old['disjoint_prior'])|{c['video'] for x in old['groups'] for c in x}
    records=set()
    classes=collections.Counter()
    for group,p in zip(domestic,selected['home']):
        assert len({s['label'] for s in group})==3 and len(p['clips'])==3
        for i,(s,c) in enumerate(zip(group,p['clips'])):
            records.add(s['video'])
            classes[s['label']]+=1
            assert c['bits']==[int(i==j) for j in range(3)] and c['stems']==[t['stem'] for t in group]
            assert Path(c['path']).name==s['name']
            forms.add(c['wave'])
            audio.add(c['pcm'])
    assert len(records)==144 and not prior&records
    assert len(forms)==1296 and len(audio)==720 and not read(A/'pcm.json')['exclusions']
    counts['domestic']=dict(classes)
    return dict(parents=len(audio),rendered=len(forms),fsd_uploaders=len(people),videos=len(records),
        training_pairs=len(seen_pairs),training_vocabulary=len(topics),sources_by_name=counts),people,audio,files


def human(people,audio,files):
    c=read(A/'crowd.json')
    ph=Path('phase2/a-final-v1')
    assert c['license']==sha(ph/'LICENSE-Clotho-AQA.txt') and c['old_manifest']==sha(ph/'manifest.json')
    prior={r['recording'] for r in read(ph/'manifest.json')['rows']}
    rows=c['recordings']
    assert len(rows)==len({s['pcm'] for s in rows})==473 and len(prior)==257
    chooser=lambda e:digest(('reuse-20261214|'+e['file']).encode())
    choices={}
    ids=set()
    for s in rows:
        assert s['earlier']==(s['file'] in prior)
        assert s['unanimous']==all(k in (0,3) for k in s['yes'])
        link=re.findall(r'/sounds/([0-9]+)',s['source'])
        if link:ids.add(link[-1])
        if s['balanced']:
            winner=choices.get(s['author'],s)
            if chooser(s)<=chooser(winner):choices[s['author']]=s
    selected=sorted(choices.values(),key=lambda e:(e['duration'],chooser(e)))
    assert len(selected)==198 and set(c['swaps'])=={e['key'] for e in selected}
    for i,s in enumerate(selected):assert c['swaps'][s['key']]==selected[i^1]['key']
    return dict(summary=c['summary'],swaps=len(selected)//2,
             fsd_common_authors=len(people&set(r['author'] for r in rows)),
             common_identifiers=len(files&ids),common_pcm=len(audio&set(r['pcm'] for r in rows)))


def main():
    tag=locked()
    cfg=read(A/'lock.json')
    q=rerun_selection()
    meta,people,audio,files=sources()
    other=human(people,audio,files)
    report=dict(lock=tag,inputs=len(cfg['prepared']),checks=q,choices=cfg['choices'],
        family=family_stamp(),human=human_stamp(),offsets=offsets(),
        sources=meta,clotho=other)
    assert locked()==tag
    save(A/'verified_plan.json',report)
    print('Plan verified',tag,meta['parents'],meta['rendered'],'Clotho cross-check',
          {k:v for k,v in other.items() if k!='summary'})


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
