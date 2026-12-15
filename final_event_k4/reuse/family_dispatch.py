"""Use the shared physical-card lock with the old panel's model-specific import paths."""
import fcntl,os,sys,subprocess
from dispatch import choose,event,own,query,job_env,B
from family_design import A,K,FAMILIES,stamp,sha


def start(owner,name,m,stage):
    assert m in FAMILIES and stage in ('train','encode','decode') and name.isidentifier()
    assert os.sched_getaffinity(0)<=set(range(4))
    with (K/'tmp/panel-gpu.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        modern=(B/'cuda13/torch').exists() and os.environ.get('REUSE_TORCH','modern')=='modern'
        floor,pool=25000,21500
        card=choose(modern,floor)
        (B/'waiting.json').unlink(missing_ok=True)
        g=card['index']
        env=job_env(g,m)
        libs=['voxtral_deps'] if m=='voxtral' else ['panel_deps','dasheng_deps','phi_deps']
        path=([B/'cuda13'] if modern else [])+[K/'cache'/v for v in libs]
        env.update(PYTHONPATH=os.pathsep.join(str(p.resolve()) for p in path),
                   REUSE_POOL_MIB=str(pool),REUSE_GPU_UUID=card['uuid'],REUSE_GUARD=str(guard.fileno()),
                   PYTHONDONTWRITEBYTECODE='1',TRITON_CACHE_DIR=str(B.resolve()/'triton'),
                   CUDA_CACHE_PATH=str(B.resolve()/'cuda-cache'),TORCHINDUCTOR_CACHE_DIR=str(B.resolve()/'inductor'))
        script=A/'family.py'
        info=dict(name=name,task='family',model=m,args=[stage],gpu=g,uuid=card['uuid'],
            device=card['name'],min_free_mib=floor,free_mib=int(card['memory.free']),
            pool_mib=pool,runtime='cu130' if modern else 'venv',script=sha(script),stamp=stamp())
        if any(own(v['pid']) for v in query('compute-apps',['pid'])):raise RuntimeError('Concurrent account job')
        with (B/(name+'-'+m+'.log')).open('a') as log:
            p=subprocess.Popen([sys.executable,'-u',str(script),m,stage],env=env,stdout=log,
                stderr=subprocess.STDOUT,pass_fds=(guard.fileno(),owner.fileno()))
            info['pid']=p.pid
            event('start',**info)
            rc=p.wait()
            event('exit',rc=rc,**info)
            if rc:raise SystemExit(rc if rc>0 else 128-rc)


if __name__=='__main__':
    assert __debug__
    name,models,stage=sys.argv[1:]
    B.mkdir(parents=True,exist_ok=True)
    with (A/'.lock').open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX)
        for m in models.split(','):start(owner,name,m,stage)
