"""Verify that one stored human example supplies the selectable pair and both short answers."""
import gzip
import json

import numpy as np
from design import read,sha,A,MODELS
from open_report import normalized
from recovery_view import trim


def attach(db):
    source=read(A/'reply_inputs.json')
    refs=read(A/'reply_annotations.json')['labels']
    keys=[r['key'] for r in db['field']]
    assert len(keys)==80 and len(set(keys))==80 and keys==sorted(keys)
    for m in MODELS:
        root=A/m
        info=root/'reply_read/complete.json'
        result=read(root/'reply_results.json')
        assert result['source']['read']==sha(info)
        assert result['combined']['source']==sha(root/'field_results.json')
        entries=read(info)['files']
        orig=read(root/'field_write/complete.json')['archive']
        queries=[]
        for key in keys:
            p=root/'reply_read'/(key+'.json.gz')
            assert sha(p)==entries[p.name]
            record=json.loads(gzip.decompress(p.read_bytes()))
            assert record['key']==key
            v=record['result']
            anchor=orig[key]['codes']['adaptive']['file']
            assert anchor==v['hashes']['adaptive']
            prompts=source['prompts'][key]
            sentences=[]
            for j,prompt in enumerate(prompts):
                allowed=refs[key][j]
                gold={normalized(r) for r in allowed}
                x=v['outputs']['adaptive'][j]['text']
                sentences.append(dict(prompt=prompt,reference=allowed,text=x,correct=normalized(x) in gold))
            queries.append(dict(file=anchor[:16],words=sentences))
        stats=result['combined']['summary']
        pack=db['models'][m]['suffix']
        v=pack['sets']['human']
        z=np.asarray(v['groups'])
        yes=np.where(np.array([True,False])[:,None,None],z>=0,z>0)
        pick=np.abs(z[...,0])<pack['threshold']
        full=yes[...,1]
        selected=np.where(pick,full,yes[...,0])
        f=np.array([sum(w['correct'] for w in c['words'])/2 for c in queries])
        truth=np.asarray([row['bits'] for row in db['field']],dtype=bool)[:,None,None,:]
        for name,decision in [('adaptive',full),('selective',selected)]:
            pair=(truth&decision).sum(-1)*(~truth&~decision).sum(-1)/4
            assert abs(stats[name]['word']['mean']-100*f.mean())<1e-9
            assert abs(stats[name]['joint']['mean']-100*(pair*f[:,None,None]).mean())<1e-9
        v['mixed']=dict(queries=queries,summary={k:trim(stats[k]['joint']) for k in
               ('adaptive','selective','matched','swap_selective','text','frame')})
