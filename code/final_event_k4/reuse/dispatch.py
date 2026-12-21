"""One active physical GPU for the account. Wait on process exits, retain run records."""
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys

K = Path('final_event_k4')
A = K / 'reuse'
B = A / 'build'
sys.path.insert(0, str(K / 'evidence_scope'))
from same_card import job_env, query


def own(pid):
    try:
        return Path('/proc', pid).stat().st_uid == os.getuid()
    except FileNotFoundError:
        return False


def event(action, **details):
    d = dict(utc=datetime.now(timezone.utc).isoformat(), action=action, **details)
    with (A / 'events.jsonl').open('a') as f:
        f.write(json.dumps(d, sort_keys=True) + '\n')
    print(json.dumps(d), flush=True)


def choose(modern, minimum):
    while True:
        cards = query('gpu', ['index','uuid','name','memory.free','memory.total','compute_cap','utilization.gpu'])
        clients = query('compute-apps',['gpu_uuid','pid'])
        ours = [r['pid'] for r in clients if own(r['pid'])]
        eligible = [c for c in cards if c['compute_cap'] in (('12.0','8.6','8.9') if modern else ('8.6','8.9'))]
        assert eligible
        eligible.sort(key=lambda c:(int(c['utilization.gpu']) > 10, -int(c['memory.free']), int(c['index'])))
        if not ours:
            for c in eligible:
                if int(c['memory.free']) >= minimum:
                    return c
        pids = ours or [r['pid'] for r in clients if any(r['gpu_uuid']==c['uuid'] for c in eligible)]
        (B/'waiting.json').write_text(json.dumps(dict(start=datetime.now(timezone.utc).isoformat(),
            candidates=[c['index'] for c in eligible], account_gpu_clients=len(ours), minimum=minimum)))
        fds=[]
        poll=select.poll()
        try:
            for i in set(pids):
                try:
                    fd=os.pidfd_open(int(i))
                except ProcessLookupError:
                    break
                fds.append(fd)
                poll.register(fd,select.POLLIN)
            else:
                # Some CUDA contexts close before their host process terminates.
                poll.poll(120000 if fds else 3000)
        finally:
            for fd in fds:
                os.close(fd)


def start(owner, task, model, args, name):
    assert model in ('qwen','dasheng') and task.isidentifier() and name.isidentifier()
    modern = (B/'cuda13/torch').exists() and os.environ.get('REUSE_TORCH','modern')=='modern'
    if os.environ.get('REUSE_TORCH')=='venv': modern=False
    minimum=int(os.environ.get('REUSE_MIN_MIB','25000'))
    pool=int(os.environ.get('REUSE_POOL_MIB','21500'))
    assert minimum>=pool+2400
    with (K/'tmp/panel-gpu.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        card=choose(modern, minimum)
        (B/'waiting.json').unlink(missing_ok=True)
        gpu=card['index']
        env=job_env(gpu,model)
        env.update(REUSE_POOL_MIB=str(pool),REUSE_GPU_UUID=card['uuid'],REUSE_GUARD=str(guard.fileno()),
                   PYTHONDONTWRITEBYTECODE='1',TRITON_CACHE_DIR=str(B.resolve()/'triton'),
                   CUDA_CACHE_PATH=str(B.resolve()/'cuda-cache'),TORCHINDUCTOR_CACHE_DIR=str(B.resolve()/'inductor'))
        if modern:
            env['PYTHONPATH']=os.pathsep.join(filter(None,(str(B.resolve()/'cuda13'),env.get('PYTHONPATH'))))
        script=A/(task+'.py')
        assert script.is_file()
        record=dict(name=name, task=task, model=model, args=args, gpu=gpu, uuid=card['uuid'],
                    device=card['name'], min_free_mib=minimum, free_mib=int(card['memory.free']),
                    pool_mib=pool, runtime='cu130' if modern else 'venv',
                    script=hashlib.sha256(script.read_bytes()).hexdigest())
        clients=query('compute-apps',['pid'])
        if any(own(r['pid']) for r in clients):raise RuntimeError('Concurrent account job at admission')
        with (B/(name+'-'+model+'.log')).open('a') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(script),model,*args], env=env,
                pass_fds=(guard.fileno(),owner.fileno()),stdout=log,stderr=subprocess.STDOUT)
            record['pid']=proc.pid
            event('start',**record)
            rc=proc.wait()
            event('exit',rc=rc,**record)
            if rc: raise SystemExit(rc if rc>0 else 128-rc)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    B.mkdir(exist_ok=True)
    name,task,models,*args = sys.argv[1:]
    with (A/'.lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX)
        for model in models.split(','):
            start(mutex,task,model,args,name)
