"""Serialize training and inference under the shared workstation GPU lock."""
import datetime
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path
from pairing import D,K,MODELS,lock,read,sha

sys.path.insert(0,str(K/'model_panel'))
sys.path.insert(0,str(K/'evidence_scope'))
from idle_gpu import select_card,query
from same_card import job_env

def record(**entry):
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    out=dict(time=stamp,**entry)
    with (D/'events.jsonl').open('a') as f:
        f.write(json.dumps(out)+'\n')
    print(out,flush=True)

def run(stage,m,owner):
    root=D/m/dict(train='fit',evaluate='test',domestic_eval='domestic')[stage]
    design=lock()
    if stage=='evaluate':
        from read_plan import score_lock
        design=score_lock()
    if stage=='domestic_eval':
        from domestic_plan import domestic_lock
        design=domestic_lock()
    complete=root/'complete.json'
    if not complete.exists():
        with (K/'tmp/panel-gpu.lock').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            os.environ['EVENT_SHARED_MIN_FREE_MIB']='25000'
            gpu=select_card('5',['coupling',stage,m])
            device=next(r for r in query('gpu',['index','uuid','memory.free']) if r['index']==gpu)
            assert int(device['memory.free'])>=25000
            other=[]
            for a in query('compute-apps',['pid']):
                try:
                    if Path('/proc',a['pid']).stat().st_uid==os.getuid():
                        other.append(a['pid'])
                except FileNotFoundError:
                    pass
            if other: raise RuntimeError('Another account job started before launch')
            with (D/f'{stage}-{m}.log').open('a') as log:
                p=subprocess.Popen([sys.executable,'-u',str(D/f'{stage}.py'),m],
                    env=job_env(gpu,m),pass_fds=(guard.fileno(),owner.fileno()),
                    stdout=log,stderr=subprocess.STDOUT)
                info=dict(stage=stage,model=m,gpu=gpu,uuid=device['uuid'],pid=p.pid,design=design)
                record(event='start',**info)
                rc=p.wait()
                record(event='exit',returncode=rc,**info)
                if rc: raise SystemExit(rc)
    data=read(complete)
    assert data['model']==m and data['design']==design
    assert all(sha(root/name)==value for name,value in data['files'].items())
    print('Verified',stage,m,len(data['files']),'files',flush=True)

def main():
    stage=sys.argv[1]
    assert stage in ('train','evaluate','domestic_eval') and __debug__
    with (D/'.lock').open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX)
        for m in MODELS:
            run(stage,m,owner)

if __name__=='__main__':
    main()
