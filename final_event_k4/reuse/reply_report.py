"""CPU recount of exact short outputs and mixed binary plus generated successes."""
import collections
import gzip
import json
import os
import sys
import numpy as np
from worker import A
from design import MODELS,sha,read,save
from reply_data import verify,cohorts,references,path,waves,SIZES
from reply_design import PLAN,STEPS,tag,folder,job,cases
from open_report import score,METRICS,LIMIT
from crowd_report import Clusters,invariant
from measures import pred
import field_report as binary

BASIC=('matched','text','full')
READS=('adaptive','frame')
CODES=READS+('swap_adaptive','swap_frame')
ARMS=BASIC+CODES+('opus',)
MODES=('groups','crossed')


def generated(row,eos,arms):
    assert set(row)==set(arms)
    for name,x in row.items():
        assert len(x)==(48 if name=='matched' else 2)
        for v in x:
            ids=v['ids']
            assert 1<=len(ids)<=LIMIT and all(type(i) is int and i>=0 for i in ids)
            assert isinstance(v['text'],str) and v['ended']==(ids[-1] in eos)
            assert not set(ids[:-1])&set(eos) and (v['ended'] or len(ids)==LIMIT)


def records(m,stage,lock):
    root=folder(m,stage)
    info=read(root/'complete.json')
    assert info['job']==job(m,stage,lock)
    result={}
    keys=cases(stage)
    assert len(keys)==len(info['files'])
    for k in keys:
        file=root/(k+'.json.gz')
        assert sha(file)==info['files'][file.name]
        v=json.loads(gzip.decompress(file.read_bytes()))
        assert v['job']==info['job'] and v['key']==k
        item=result[k]=v['result']
        generated(item['outputs'],info['eos'],dict(write=BASIC,read=CODES,opus=['opus'])[stage])
        if stage=='write':assert item['archive']==info['archive'][k]
    return result


def archived(m,keys):
    from open_design import stamp
    folder=A/m/'open_baseline'
    pin=read(folder/'complete.json')
    assert pin['stamp']==stamp() and pin['source']==sha(A/m/'crowd_encode/complete.json')
    archive=read(A/m/'natural_write/complete.json')['archive']
    assert set(archive)==set(keys)
    result={}
    for k in keys:
        f=folder/(k+'.json.gz')
        assert sha(f)==pin['files'][f.name]
        v=json.loads(gzip.decompress(f.read_bytes()))
        assert v['key']==k and v['stamp']==pin['stamp'] and v['model']==m
        answers={a:v['outputs'][a] for a in BASIC}
        generated(answers,pin['eos'],BASIC)
        result[k]=dict(archive=archive[k],outputs=answers)
    return result


def score_all(outputs,refs):
    """Keep the initial-prompt and fit axes, so the same write can serve multiple queries."""
    assert len(refs)==2 and all(len(t)==3 for t in refs)
    assert set(outputs)==set(ARMS)
    out={}
    for name,items in outputs.items():
        shape=(6,4,2) if name=='matched' else (1,1,2)
        perf=[score(value,refs[i%2],outputs['full'][i%2]) for i,value in enumerate(items)]
        out[name]={k:np.array([v[k] for v in perf],float).reshape(shape) for k in METRICS}
    return out


def observations(m,lock,cache):
    clips,swap=cohorts()
    answers=references()
    written,decoded,wave=[records(m,stage,lock) for stage in STEPS]
    written.update(archived(m,[k for k in clips if k[0]=='c']))
    field=read(A/m/'field_write/complete.json')['archive']
    streams=waves()
    assert set(written)==set(clips)==set(decoded)==set(wave)
    data={}
    for k,c in clips.items():
        enc,dec,control=written[k],decoded[k],wave[k]
        archive=enc['archive']
        assert archive['wave']==c['wave'] and archive['frames']>0
        if k[0]=='f':assert archive==field[k]
        assert dec['other']==swap[k] and set(dec['hashes'])==set(CODES)
        for name in READS:
            r=archive['codes'][name]
            assert r['file']==dec['hashes'][name] and r['bytes']==SIZES[m]
            assert dec['hashes']['swap_'+name]==written[swap[k]]['archive']['codes'][name]['file']
            if cache:
                p=path(m,k,name)
                assert sha(p)==r['file'] and p.stat().st_size==SIZES[m]
                if k[0]!='c' and name=='adaptive':
                    from progressive import original
                    from sources import digest
                    assert digest(original(p.read_bytes(),SIZES[m]//8))==archive['original']
        spec=streams[k]['codes'][m]
        assert all(control[q]==spec[q] for q in ('file','pcm'))
        outputs={**enc['outputs'],**dec['outputs'],**control['outputs']}
        data[k]=score_all(outputs,answers[k])
    return data


def draw_for(keys,swap,bootstrap):
    labels=[min(k,swap[k]) for k in keys]
    assert set(collections.Counter(labels).values())=={2}
    return Clusters(labels,bootstrap).ci


def compare(arm,contrasts,mode):
    controls=('matched','text','swap_'+arm,'full')
    lower={b:contrasts[arm+'-'+b]['any'][mode][0] for b in controls}
    return dict(lower=lower,passed=all(v>=-5 if k=='full' else v>0 for k,v in lower.items()))


def summarize(ids,data,ci):
    # Each recording has the same two generated questions, each with the same weight.
    values={a:{t:np.stack([data[k][a][t].mean((1,2)) for k in ids]) for t in METRICS} for a in ARMS}
    stats={a:{t:ci(x) for t,x in vals.items()} for a,vals in values.items()}
    diff={}
    for arm in READS:
        controls=['matched','text','swap_'+arm,'full','opus']
        if arm=='adaptive':controls.append('frame')
        for old in controls:
            diff[arm+'-'+old]={t:ci(values[arm][t]-values[old][t]) for t in METRICS}
    tests={a:{mode:compare(a,diff,mode) for mode in MODES} for a in READS}
    return dict(files=len(ids),questions=2*len(ids),clusters=len(ids)//2,
                summary=stats,contrasts=diff,tests=tests)


def mixed(scores,bits,word):
    """Use one common initial write, every complementary follow-up and either word question."""
    truth=np.asarray(bits,bool)
    assert np.sum(truth)==2 and scores.shape[1:]==(4,4,2,2)
    assert word.shape[1:] in ((1,2),(4,2))
    assert len(word)==1 or len(word)==len(scores)==6
    p=pred(scores)
    w,y,n=np.asarray([(w,y,n) for w in range(4) for y in range(4) for n in range(4)
                      if w!=y and w!=n and truth[y] and not truth[n]]).T
    assert len(w)==8 and np.all(np.bincount(w)==2)
    pair=p[:,w,y]&~p[:,w,n]
    reply=np.broadcast_to(word,(len(scores),4,2))[:,w]
    both=pair[:,:,:,None]*reply[:,:,None,:]
    result=dict(joint=both.mean((1,2,3)),binary=pair.mean((1,2)),word=reply.mean((1,2)))
    for item in ('binary','word'):assert np.all(result['joint']<=result[item])
    return result


def combination(m,data,inputs,swap,ci,reserved):
    keys=sorted(k for k in inputs if k[0]=='f')
    assert len(keys)==80
    pin=binary.tag()
    write,readback=[binary.access(m,s,pin,keys) for s in ('write','read')]
    full=read(A/m/'field_results.json')
    for s in ('write','read'):
        assert full['inputs'][s]==sha(binary.location(m,s)/'complete.json')
    threshold=full['threshold']
    groups={}
    for k in keys:
        base=write[k]['scores']
        out=dict(matched=np.asarray(base['matched']),text=invariant(np.asarray(base['text'])[None]),
                 full=invariant(np.asarray(base['native'])[None]))
        for prefix,src,role in (('',k,'own'),('swap_',swap[k],'other')):
            item=readback[src]
            assert item['other']==swap[src]
            def raw(code):return np.asarray(item['codes'][code]['answers'][role])
            for code in READS:out[prefix+code]=invariant(raw(code))
            a=raw('half')
            selected=np.where(binary.request(a,threshold)[...,None],raw('adaptive'),a)
            out[prefix+'selective']=invariant(selected)
        def word(t):return data[k][t.replace('selective','adaptive')]['any']
        groups[k]={name:mixed(z,inputs[k]['bits'],word(name)) for name,z in out.items()}
    arrays={name:{metric:np.stack([groups[k][name][metric] for k in keys])
                  for metric in ('joint','binary','word')} for name in groups[keys[0]]}
    stats={name:{field:ci(vals) for field,vals in v.items()} for name,v in arrays.items()}
    for name,v in stats.items():
        b=full['summary']['native' if name=='full' else name]['redirect_pair']
        w=reserved['summary'][name.replace('selective','adaptive')]['any']
        for a,prev in ((v['binary'],b),(v['word'],w)):
            assert abs(a['mean']-prev['mean'])<1e-8
    diff={}
    for name in ('adaptive','selective'):
        for base in ('matched','text','swap_'+name,'full','frame'):
            diff[name+'-'+base]=ci(arrays[name]['joint']-arrays[base]['joint'])
    return dict(files=80,clusters=40,source=sha(A/m/'field_results.json'),summary=stats,contrasts=diff)


def report(m,lock,cache):
    data=observations(m,lock,cache)
    clips,swap=cohorts()
    plan=read(PLAN)
    groups={}
    for part,prefixes in plan['study'].items():
        keys=sorted(k for k in clips if k[0] in prefixes)
        ci=draw_for(keys,swap,plan['bootstrap'])
        result=groups[part]=summarize(keys,data,ci)
        print(m,part,len(keys),{a:round(v['any']['mean'],2) for a,v in result['summary'].items()})
        print('Adaptive',result['tests']['adaptive']['groups'])
    ids=sorted(k for k in clips if k[0]=='f')
    mixed_result=combination(m,data,clips,swap,draw_for(ids,swap,plan['bootstrap']),groups['reserved'])
    assert [groups[k]['files'] for k in ('primary','reserved','additional','recheck')]==[164,80,84,198]
    old=read(A/m/'open_results.json')['subsets']['primary']['summary']
    for a in BASIC:
        assert abs(groups['recheck']['summary'][a]['any']['mean']-old[a]['any']['mean'])<1e-9
    print(m,'All three answers correct', {k:round(v['joint']['mean'],2) for k,v in mixed_result['summary'].items()})
    return dict(plan=lock,model=m,source={s:sha(folder(m,s)/'complete.json') for s in STEPS},
                baseline=sha(A/m/'open_baseline/complete.json'),conditions=groups,combined=mixed_result)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    check='--cache' in sys.argv
    verify(check)
    lock=tag()
    data={m:report(m,lock,check) for m in MODELS}
    result={a:{how:all(v['conditions']['primary']['tests'][a][how]['passed'] for v in data.values())
               for how in MODES} for a in READS}
    for m,v in data.items():save(A/m/'reply_results.json',v)
    save(A/'reply_decision.json',dict(plan=lock,models={m:sha(A/m/'reply_results.json') for m in MODELS},
               primary='adaptive',tests=result))
    print('Generated answers on new recordings',result,flush=True)
