"""Validate a terminated reader's contiguous prefix without evaluating any rates."""
from datetime import datetime,timezone
from pathlib import Path
import os
import gzip
import json
import sys
from worker import A,C
from design import groups,locked,sha,read
from metrics import arms,spotcheck
from sources import freeze


def recover(model,token):
    assert model in ('qwen','dasheng') and token.isidentifier()
    root=A/model
    folder=root/'decode'
    assert not (folder/'complete.json').exists()
    events=[json.loads(v) for v in (A/'events.jsonl').read_text().splitlines()]
    key=[e for e in events if e['task']=='score' and e['model']==model and e['args']==['decode']]
    event=key[-1]
    assert event['action']=='exit' and event['name']==token and event['rc']!=0
    assert event['script']==sha(A/'score.py')
    assert not Path('/proc',str(event['pid'])).exists()
    assert int((A/'build'/(token+'.exit')).read_text())!=0
    config=locked()
    parent=root/'encode/complete.json'
    manifest=read(parent)
    assert manifest['lock']==config and manifest['model']==model and manifest['stage']=='encode'
    done={}
    ids=read(A/'lock.json')['groups']
    paths=sorted(folder.iterdir())
    assert len(paths)<len(ids)
    assert set(p.name for p in paths)=={k+'.json.gz' for k in ids[:len(paths)]}
    for j,(name,clips) in enumerate(groups()):
        assert ids[j]==name
        if j==len(paths):break
        source=C/'records'/model/(name+'.npz')
        code=sha(source)
        assert code==manifest['records'][source.name]
        rows=[]
        for stage in ('encode','decode'):
            p=root/stage/(name+'.json.gz')
            info=json.loads(gzip.decompress(p.read_bytes()))
            assert (info['model'],info['stage'],info['key'],info['lock'])==(model,stage,name,config)
            assert len(info['clips'])==len(clips) and info['packets']==code
            if stage=='encode':
                assert sha(p)==manifest['files'][p.name]
                assert [r['wave'] for r in info['clips']]==[c['wave'] for c in clips]
            else:done[p.name]=sha(p)
            rows.append(info['clips'])
        spotcheck(rows[1][0])
        if clips[0]['tag']=='home':arms(*rows)
        else:
            for i in range(2):arms(rows[0][i::2],rows[1][i::2])
    assert len(done)==len(paths) and locked()==config
    record=dict(event=event,lock=config,completed=done,next_group=ids[len(paths)],previous=sha(parent))
    dest=A/('resume_'+token+'.json')
    record['utc']=read(dest)['utc'] if dest.exists() else datetime.now(timezone.utc).isoformat()
    freeze(dest,record)
    print('Verified',len(done),'groups, next',record['next_group'],'snapshot',sha(dest))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    recover(*sys.argv[1:])
