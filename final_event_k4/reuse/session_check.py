"""Exercise a cached binary sequence followed by Direct word generation on old stimuli."""
import os
import sys
from worker import A
from design import read,save,sha,MODELS
from suffix import cutoff,LENGTH,decision
from suffix_check import example,cases,logits
from demo_check import invoke

LAST='What is one sound you can hear?'


def compare(m,item,records):
    # The earlier development screen used seed 17 and the A-first layout here.
    # Batched and live forwards can differ in their last BF16 digits.
    [(key,i)]=[(key,i) for key,g in cases() for i,c in enumerate(g) if c['wave']==item['wave']]
    dev=A/m/'prefix_dev'
    saved=logits(dev,read(dev/'complete.json'),key)[i]['answers']
    diffs=[]
    for j,r in enumerate(records):
        for field in ('first','result'):
            if r[field] is None:continue
            full=field=='result' and r['bytes_used']==LENGTH[m]
            old=decision(saved['adaptive' if full else 'planes2'][0][j][0],0)
            assert old['answer']==r[field]['answer']
            if field=='first':
                assert (old['gap']<cutoff(m))==(r['first']['gap']<r['threshold'])
            diffs.extend(abs(x-y) for x,y in zip(old['scores'],r[field]['scores'],strict=True))
    print(m, 'archive comparison', len(diffs)//2, 'decisions agreed, max logit change',max(diffs))


def check(m,mode,execute):
    item,hashes,path=example(m)
    p=A/m/('session_'+mode+'.json')
    if execute:
        assert not p.exists() and sha(path)==hashes['adaptive']
        reply=invoke('selective',m,path,*item['stems'],'--cache',mode,'--word',LAST)
        assert reply.pop('record')==str(path)
        doc=dict(source=item['wave'],hashes=hashes,reply=reply)
    else:
        doc=read(p)
        assert doc['source']==item['wave'] and doc['hashes']==hashes
        reply=doc['reply']
    size=LENGTH[m]
    assert reply['model']==m and reply['cache']==mode and reply['bytes']==size
    assert reply['yes_option']=='A' and reply['codec']=='progressive'
    expected=read(A/'lock.json')['choices'][m]['method']
    items=reply['answers']
    assert [r['question'] for r in items]==item['stems']+[LAST]
    held=0
    for r in items[:-1]:
        assert r['format']=='binary' and r['method']==expected and r['threshold']==cutoff(m)
        assert (r['first'] is None)==(mode=='switch' and held==size)
        more=False
        if r['first'] is not None:
            assert r['first']==decision(r['first']['scores'],0)
            more=r['first']['gap']<r['threshold']
            if not more:assert r['first']==r['result']
        assert r['evaluations']==1+int(more)
        assert r['result']==decision(r['result']['scores'],0) and r['answer']==r['result']['answer']
        full=more or r['first'] is None
        assert r['bytes_used']==(size if full else size//2)
        assert r['sha256_used']==hashes['adaptive' if full else 'planes2']
        held2=max(held,r['bytes_used'])
        assert r['bytes_read']==held2-held and r['bytes_cached']==held2
        held=held2
    assert held==reply['binary_bytes']
    last=items[-1]
    assert last['format']=='word' and last['method']=='direct'
    assert last['bytes_used']==last['bytes_cached']==size and last['bytes_read']==size-held
    assert last['sha256_used']==hashes['adaptive'] and last['evaluations']==1
    assert isinstance(last['answer'],str) and 1<=len(last['tokens'])<=8
    assert reply['bytes_read']==sum(r['bytes_read'] for r in items)==size
    assert reply['evaluations']==sum(r['evaluations'] for r in items)
    if execute:save(p,doc)
    else:compare(m,item,items[:-1])
    print(m,mode,[(r['bytes_read'],r['bytes_used'],r['evaluations']) for r in items],flush=True)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for m in MODELS:
        for policy in ('fixed','switch'):
            if any(k in sys.argv and k!=m for k in MODELS):continue
            if any(k in sys.argv and k!=policy for k in ('fixed','switch')):continue
            check(m,policy,'--live' in sys.argv)
