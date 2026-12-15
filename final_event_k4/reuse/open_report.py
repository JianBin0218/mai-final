"""Answer-string scoring without task-specific aliases or a language-model judge."""
import collections,gzip,json,os,sys,re,unicodedata
from pathlib import Path
import numpy as np
from worker import A
from design import MODELS,SEEDS,read,sha,save
from open_design import stamp,LIMIT
from crowd_design import packet
from crowd_report import Clusters

WORDS='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
NUMBER={k:str(i) for i,k in enumerate(WORDS)}
COUNTS=dict(full=(1,1),text=(1,1),matched=(6,4),rewrite=(6,1),direct=(1,1),
            rebind=(6,1),swap_direct=(1,1),swap_rebind=(6,1))
METRICS=('any','votes','literal','exact_full','yesno','ended','single')


def normalized(text):
    h=unicodedata.normalize('NFKC',text).casefold()
    text=' '.join(re.findall(r'[^\W_]+',h,flags=re.UNICODE))
    return NUMBER.get(text,text)


def score(raw,ref,full):
    t=normalized(raw['text'])
    truth=[normalized(r) for r in ref]
    assert all(truth)
    s=raw['text'].strip().casefold()
    return dict(any=t in truth,votes=truth.count(t)/3.,literal=bool(s) and s in [r.strip().casefold() for r in ref],
                 exact_full=bool(t) and t==normalized(full['text']),yesno=t in ('yes','no'),
                 ended=raw['ended'],single=len(t.split())==1)


def example(table,key,j,ref):
    vals={}
    assert len(ref)==3 and j in (0,1)
    for name,items in table.items():
        seeds,early=COUNTS[name]
        assert len(items)==2*seeds*early
        marks=[score(v,ref,table['full'][j]) for v in items[j::2]]
        vals[name]={k:np.asarray([s[k] for s in marks],dtype=float).reshape(seeds,early).mean(1) for k in METRICS}
    freq=collections.Counter(normalized(t) for t in ref)
    assert '' not in freq
    highest=max(freq.values())
    majority=max(freq,key=freq.get) if highest>=2 else None
    return dict(key=key,index=j,majority=highest>=2,unanimous=highest==3,data=vals,mode=majority,outputs=table)


def rows(m,sig,verify):
    root=A/m
    source=root/'crowd_encode/complete.json'
    anchors=read(source)['archive']
    assert anchors==read(root/'crowd_decode/complete.json')['archive']
    records=read(A/'crowd.json')
    original={r['key']:r for r in records['recordings']}
    swaps=records['swaps']
    prompts=read(A/'open_prompts.json')
    refs=read(A/'open_references.json')['answers']
    assert len(refs)==473 and set(refs)==set(original)==set(anchors)==set(prompts)
    out={}
    for stage in ('baseline','read'):
        folder=root/('open_'+stage)
        info=read(folder/'complete.json')
        assert info['model']==m and info['stage']==stage and info['stamp']==sig
        assert info['source']==sha(source) and len(info['files'])==473
        for key in sorted(refs):
            f=folder/(key+'.json.gz')
            assert sha(f)==info['files'][f.name]
            r=json.loads(gzip.decompress(f.read_bytes()))
            assert r['model']==m and r['stage']==stage and r['stamp']==sig and r['key']==key
            assert r['archive']==anchors[key] and r['swap_archive']==anchors.get(swaps.get(key))
            if verify:assert sha(packet(m,key))==anchors[key]
            required={'full','text','matched','rewrite'} if stage=='baseline' else {'direct','rebind'}
            if stage=='read' and key in swaps:required|={'swap_direct','swap_rebind'}
            assert set(r['outputs'])==required
            for name,ans in r['outputs'].items():
                for a in ans:
                    ids=a['ids']
                    assert 1<=len(ids)<=LIMIT and isinstance(a['text'],str)
                    assert a['ended']==(ids[-1] in info['eos']) and not set(ids[:-1])&set(info['eos'])
                    assert a['ended'] or len(ids)==LIMIT
            out.setdefault(key,{}).update(r['outputs'])
    items=[]
    for key in sorted(refs):
        assert len(refs[key])==len(prompts[key]['questions'])==2
        for j,reference in enumerate(refs[key]):
            items.append(example(out[key],key,j,reference))
    return original,swaps,items


def summarize(items,src,config,swaps=None,majority=False):
    if swaps:
        labels=[min(r['key'],swaps[r['key']]) for r in items]
        assert set(collections.Counter(labels).values())=={4}
    else:labels=[src[r['key']]['author'] for r in items]
    ci=Clusters(labels,config)
    keys=['direct','rebind','full','text','matched','rewrite']
    if swaps:keys+=['swap_direct','swap_rebind']
    values={}
    for arm in keys:
        values[arm]={name:np.stack([r['data'][arm][name] for r in items]) for name in METRICS}
        if majority:
            assert all(r['majority'] for r in items)
            f,s=COUNTS[arm]
            correct=[[normalized(a['text'])==r['mode'] for a in r['outputs'][arm][r['index']::2]] for r in items]
            values[arm]['mode']=np.array(correct).reshape(len(items),f,s).mean(2)
    stats={k:{field:ci.ci(v) for field,v in entry.items()} for k,entry in values.items()}
    deltas={}
    tests={}
    for name in ('direct','rebind'):
        references=['matched','text','full','rewrite']+(['swap_'+name] if swaps else [])
        if name=='direct':references+=['rebind']
        for alt in references:
            deltas[name+'-'+alt]={k:ci.ci(values[name][k]-values[alt][k]) for k in
                (('any','literal','votes','mode') if majority else ('any','literal','votes'))}
        if swaps:
            decisions={}
            for how in ('groups','crossed'):
                bounds={a:deltas[name+'-'+a]['any'][how][0] for a in ('matched','text','full','swap_'+name)}
                decisions[how]=dict(lower=bounds,passed=all(v>=-5. if a=='full' else v>0. for a,v in bounds.items()))
            tests[name]=decisions
    return dict(questions=len(items),files=len({r['key'] for r in items}),clusters=len(set(labels)),
        summary=stats,contrasts=deltas,tests=tests)


def estimates(m,sig,config,verify=False):
    source,swap,observations=rows(m,sig,verify)
    parts=dict(primary=[r for r in observations if r['key'] in swap],
               all=observations,remaining=[r for r in observations if not source[r['key']]['earlier']],
               majority=[r for r in observations if r['majority']],unanimous=[r for r in observations if r['unanimous']])
    assert [len(parts[k]) for k in ('primary','all','remaining')]==[396,946,432]
    answer={}
    for k,subset in parts.items():
        v=summarize(subset,source,config,swaps=swap if k=='primary' else None,majority=k in ('majority','unanimous'))
        print(m,k,v['questions'],{a:round(b['any']['mean'],2) for a,b in v['summary'].items()},flush=True)
        answer[k]=v
    save(A/m/'open_results.json',dict(model=m,stamp=sig,subsets=answer,
         units='percent / percentage points',primary='direct',outcome='any'))
    return answer['primary']['tests']


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    sig=stamp()
    cfg=read(A/'lock.json')['bootstrap']
    results={m:estimates(m,sig,cfg,'--packets' in sys.argv) for m in MODELS}
    save(A/'open_decision.json',dict(stamp=sig,models=results,primary='direct',
        intersection={k:{h:all(s[k][h]['passed'] for s in results.values()) for h in ('groups','crossed')}
                      for k in ('direct','rebind')}))
    print(results)
