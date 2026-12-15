"""Every new stage compares on the same device used for the earlier 80 encodings."""
import os
import sys

from worker import A
from design import MODELS,read
from same_encoder import run
from reply_design import STEPS,tag
import field_design
import json


def marker(model):
    events=A/'events.jsonl'
    data=[json.loads(row) for row in events.read_text().splitlines()]
    done=[e for e in data if e['action']=='exit' and e['model']==model and e['task']=='field_score'
          and e['args']==['write'] and not e['rc']]
    assert len(done)==1
    e=done[0]
    index=read(field_design.location(model,'write')/'complete.json')
    assert index['job']==field_design.job(model,'write',field_design.tag())
    assert e['uuid']==index['gpu']['id'] and e['device']==index['gpu']['hardware']
    assert len(index['archive'])==80 and len(index['files'])==80
    return e


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    token,m,stage=sys.argv[1:]
    assert m in MODELS and stage in STEPS
    tag()
    run(m,token,marker(m),'reply_score',[stage])
