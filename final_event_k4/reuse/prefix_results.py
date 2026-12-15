"""Paired analysis of one common prefix fraction, conditional on a passed screen."""
import gzip
import json
import os
import sys
import numpy as np

from worker import A
from design import MODELS,read,save,sha
from followup_design import DRAWS,PARTS,job,groups,location,stamp
from prefix_new import pin,decision,root,manifest,run_spec,STAGES
from adaptive_report import values,estimate,FIELDS
from plane_pilot import count_rows
from analyze import Draws

METHODS=('adaptive','planes','whole','opus')
TYPES=('groups','crossed')


def comparisons(data):
    rows=[q[0] for q in data]
    summary=estimate(rows,DRAWS,METHODS)
    draw=Draws(len(rows),DRAWS)
    for a in ('adaptive','whole','opus'):
        summary['contrasts']['planes-'+a]={}
        for field in FIELDS:
            contrast=np.stack([r['planes'][field]-r[a][field] for r in rows])
            summary['contrasts']['planes-'+a][field]=draw.estimate(contrast)
    summary['contrasts']['whole-opus']={f:draw.estimate(np.stack([r['whole'][f]-r['opus'][f] for r in rows]))
                                        for f in FIELDS}
    for kind in TYPES:
        p=summary['contrasts']
        def lower(a):return p['planes-'+a]['match_pair'][kind][0]
        tests=summary['tests']
        passed=tests['planes'][kind]['passed']
        keep=lower('adaptive')>=-5.
        summary.setdefault('claims',{})[kind]=dict(prefix=passed,retains=keep,success=passed and keep,
            above_whole=lower('whole')>0.,above_opus=lower('opus')>0.,
            pass_whole=tests['whole'][kind]['passed'],pass_opus=tests['opus'][kind]['passed'])
    gaps=[y for _,info in data for y in info]
    assert len(gaps)==4*len(data)
    summary['certificates']=dict(equal=sum(z==0. for z in gaps),n=len(gaps),
                                 mean=float(np.mean(gaps)),maximum=max(gaps))
    return summary


def index(m,plan):
    old=stamp()
    published=read(A/m/'followup_results.json')
    assert published['plan']==old
    where={}
    for phase in ('write','read'):
        d=location(m,phase)
        assert published['pins'][phase]==sha(d/'complete.json')
        info=read(d/'complete.json')
        assert info['job']==job(m,phase,old)
        where[phase]=(d,info)
    for phase in STAGES:
        d=root(m,phase)
        info=read(d/'complete.json')
        assert info['job']==run_spec(m,phase) and len(info['files'])==sum(PARTS.values())
        where[phase]=(d,info)
    archive=read(manifest(m))
    assert archive['plan']==plan and archive['model']==m
    receipts=where['write'][1]['receipts']
    def clips(k,key):
        d,info=where[k]
        f=d/(key+'.json.gz')
        assert sha(f)==info['files'][f.name]
        row=json.loads(gzip.decompress(f.read_bytes()))
        assert row['key']==key and row['job']==info['job'] and len(row['clips'])==4
        return row['clips']
    data={k:[] for k in PARTS}
    for key,g in groups():
        v={k:clips(k,key) for k in where}
        cohort=g[0]['tag']
        rows=[]
        gaps=[]
        for i,c in enumerate(g):
            entry=archive['groups'][key][i]
            assert entry['wave']==c['wave']==receipts[key][i]['wave']
            assert all(t[i]['wave']==c['wave'] for t in v.values())
            base=entry['base']
            assert base==receipts[key][i]['files']['adaptive']['sha']==v['read'][i]['files']['adaptive']['sha']
            row={k:w for k,w in v['write'][i]['answers'].items() if k in ('matched','full')}
            row['adaptive']=v['read'][i]['answers']['adaptive']
            for stage,methods in STAGES.items():
                item=v[stage][i]
                assert set(item['answers'])==set(item['signatures'])==set(methods)
                for name in methods:
                    rec=entry['items'][name]
                    assert rec['bytes']==where[stage][1]['job']['size'] and rec['sha']==item['signatures'][name]
                    row[name]=item['answers'][name]
                    if name=='planes':
                        assert 0<rec['score']<=rec['bound']
                        gaps.append(1-rec['score']/rec['bound'])
            rows.append(row)
        stats=values(m,rows,METHODS)
        for arm in METHODS:assert np.array_equal(count_rows(rows,arm),stats[arm]['match_pair'])
        data[cohort].append((stats,gaps))
    results={}
    for k,n in PARTS.items():
        assert len(data[k])==n
        result=comparisons(data[k])
        for name in ('adaptive','matched','rewrite'):
            for f in FIELDS:
                assert result['summary'][name][f]==published['conditions'][k]['summary'][name][f]
        print(m,k,{name:round(z['match_pair']['mean'],4) for name,z in result['summary'].items()})
        print('Prefix',result['claims']['groups'])
        results[k]=result
    out=dict(plan=plan,model=m,source=sha(A/m/'followup_results.json'),inputs=sha(manifest(m)),
             logs={p:sha(d/'complete.json') for p,(d,_) in where.items()},conditions=results)
    save(A/m/'prefix_results.json',out)
    return results


def run():
    tag=pin()
    data={m:index(m,tag) for m in MODELS}
    result={}
    for k in PARTS:
        result[k]={}
        for mode in TYPES:
            def claims(m):return data[m][k]['claims'][mode]
            result[k][mode]={key:all(claims(m)[key] for m in MODELS) for key in claims('qwen')}
    assert tag==pin()
    print('Common results',result)
    save(A/'prefix_checks.json',dict(plan=tag,divisor=decision(),joint=result,
        reports={m:sha(A/m/'prefix_results.json') for m in MODELS}))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    run()
