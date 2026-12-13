"""Run ready readers alongside the main reader on its physical card; log concurrent timing windows."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import select
import subprocess
import sys
import time

D=Path('final_event_k4/evidence_scope')
TMP=D.parent/'tmp'
ROOT=Path.cwd()
# Budget the PyTorch pool separately from CUDA context, buffers and the incumbent's headroom.
JOBS=[
 ('spoken','voxtral','spoken_repairs/evaluate_spoken.py','spoken_repairs/voxtral.json',16384,12288),
 ('pcm','voxtral','spoken_reference/pcm_eval.py','spoken_reference/pcm_voxtral.json',15360,11776),
 ('primary','dasheng','score.py','dasheng/audit.json',24576,21504),
 ('cross','voxtral','natural_crossover/cross_reader.py','natural_crossover/voxtral.json',15616,13312),
 ('support','voxtral','answer_support/listen.py','answer_support/voxtral.json',15360,12288),
 ('order','voxtral','order_control/evaluate_order.py','order_control/voxtral/results.json',15616,13312),
]
# Once Qwen exits, its physical-card slot can run the remaining frozen readers
# beside the existing MiDasheng main worker. The legacy queue remains the fallback.
SUCCESSOR=[("detail_voxtral","voxtral","prefix_detail/reader.py","prefix_detail/voxtral.json",15616,13312),
           ("detail_qwen","qwen","prefix_detail/reader.py","prefix_detail/qwen.json",22528,19968)]
for kind,script,output,extra in (
    ("spoken","spoken_repairs/evaluate_spoken.py","spoken_repairs/{model}.json",False),
    ("pcm","spoken_reference/pcm_eval.py","spoken_reference/pcm_{model}.json",False),
    ("support","answer_support/listen.py","answer_support/{model}.json",False),
    ("cross","natural_crossover/cross_reader.py","natural_crossover/{model}.json",True),
    ("order","order_control/evaluate_order.py","order_control/{model}/results.json",True),
):
    for reader in ("qwen","dasheng"):
        limit=(19968 if extra else 18432)+(512 if reader=="dasheng" else 0)
        SUCCESSOR.append((kind+"_"+reader,reader,script,output.format(model=reader),limit+2560,limit))

STATE=TMP/'evidence-same-card.jsonl' 


def query(kind,columns):
    out=subprocess.check_output(['nvidia-smi','--query-'+kind+'='+','.join(columns),'--format=csv,noheader,nounits'],text=True)
    return list(csv.DictReader(out.splitlines(),fieldnames=columns,skipinitialspace=True))


def log(event,**fields):
    with STATE.open('a') as f:
        f.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),event=event,**fields))+'\n')


def snapshot(gpu,anchor):
    cards=query('gpu',['index','uuid','memory.free','memory.total'])
    card=next(r for r in cards if r['index']==gpu)
    clients=query('compute-apps',['gpu_uuid','pid','used_gpu_memory'])
    ours=[]
    for r in clients:
        try:
            if Path('/proc',r['pid']).stat().st_uid==os.getuid():ours.append(r)
        except FileNotFoundError:pass
    if not any(int(r['pid'])==anchor and r['gpu_uuid']==card['uuid'] for r in ours):
        return None
    if any(r['gpu_uuid']!=card['uuid'] for r in ours):
        raise RuntimeError('Account GPU clients span physical cards')
    return card,[r for r in clients if r['gpu_uuid']==card['uuid']]


def job_env(gpu,model):
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=gpu,EVENT_WRITER_SEED='17',
             TMPDIR=str(ROOT/TMP),XDG_CACHE_HOME=str(ROOT/D.parent/'cache'),HF_HOME=str(ROOT/D.parent/'cache/hf'),
             HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',HF_ENABLE_PARALLEL_LOADING='false',
             CUDA_MODULE_LOADING='LAZY',ARROW_DEFAULT_MEMORY_POOL='system',MALLOC_CONF='background_thread:false',
             NUMBA_CACHE_DIR=str(ROOT/D.parent/'cache/numba'))
    for k in ('RAYON_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
              'OMP_THREAD_LIMIT','NUMBA_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS','BLIS_NUM_THREADS','ARROW_IO_THREADS','GOTO_NUM_THREADS'):
        env[k]='1'
    if model=="qwen":
        env.pop("PYTHONPATH",None)
        env.setdefault("MAI_MODEL_DIR","/tmp2/b12902071/m_final/model")
        return env
    libs=['voxtral_deps'] if model=='voxtral' else ['dasheng_deps','phi_deps']
    env['PYTHONPATH']=os.pathsep.join(str(ROOT/D.parent/'cache'/v) for v in libs)
    return env


def verify_successor(gpu,anchor):
    path=Path("/proc",str(anchor),"cmdline")
    args=path.read_bytes().split(b"\x00")
    assert b"--job" in args and args[args.index(b"--job")+1]==b"primary"
    history=[json.loads(line) for line in STATE.read_text().splitlines()]
    admitted=[r for r in history if r["event"]=="start" and r.get("pid")==anchor]
    assert len(admitted)==1
    r=admitted[0]
    assert (r["job"],r["model"],r["gpu"])==("primary","dasheng",gpu)
    assert not Path("/proc",str(r["anchor"])).exists()
    assert (D/"qwen/audit.json").exists()
    return "dasheng"


def child(gpu,anchor,job,successor=False):
    # A short job can become eligible at a smaller pool cap after measuring the same
    # model. Both existing queue workers and a new admission use this per-card lock.
    lane="successor" if successor else "secondary"
    with (TMP/f"evidence-{lane}-gpu-{gpu}.lock").open("a") as guard:
        try:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return 75
        if (D/job[3]).exists():return 0
        if successor:
            if not Path("/proc",str(anchor)).exists():return 75
            verify_successor(gpu,anchor)
        return run_child(gpu,anchor,job,successor)


def run_child(gpu,anchor,job,successor):
    key,model,path,output,need,limit=job
    import torch
    current=snapshot(gpu,anchor)
    if current is None or int(current[0]['memory.free'])<need:return 75
    for client in current[1]:
        pid=int(client["pid"])
        if pid in (anchor,os.getpid()):continue
        try:
            if Path("/proc",str(pid)).stat().st_uid==os.getuid():return 75
        except FileNotFoundError:pass
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==gpu
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(limit*1024**2/total,0)
    script=(D/path).resolve()
    sys.path[0]=str(script.parent)
    sys.argv=[str(script),model,'human']
    log('start',job=key,model=model,gpu=gpu,uuid=current[0]['uuid'],anchor=anchor,anchor_model="dasheng" if successor else "qwen",pid=os.getpid(),
        free_mib=int(current[0]['memory.free']),pool_cap_mib=limit,clients=current[1],source_sha=sha256(script.read_bytes()).hexdigest())
    try:
        runpy.run_path(str(script),run_name='__main__')
        assert (D/output).is_file()
        log('complete',job=key,model=model,gpu=gpu,peak_pool_mib=torch.cuda.max_memory_reserved()/1024**2,
            output=output,output_sha=sha256((D/output).read_bytes()).hexdigest())
    except BaseException as e:
        log('failed',job=key,model=model,gpu=gpu,error=str(e)[:600]);raise
    return 0


def run(gpu,anchor,successor=False):
    assert os.sched_getaffinity(0)<=set(range(4))
    if successor:
        verify_successor(gpu,anchor)
    else:
        assert b'evidence_scope/score.py qwen human' in (Path('/proc')/str(anchor)/'cmdline').read_bytes().replace(b'\0',b' ')
        assert (Path('/proc')/str(anchor)/'fd/9').resolve()==(TMP/'panel-gpu.lock').resolve()
    jobs=SUCCESSOR if successor else JOBS
    guard_path=TMP/("evidence-successor.lock" if successor else "evidence-secondary.lock")
    with guard_path.open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        failed=set()
        while True:
            state=snapshot(gpu,anchor)
            if state is None:return
            pending=[j for j in jobs if not (D/j[3]).exists() and j[0] not in failed]
            if not pending:return
            card,clients=state
            free=int(card['memory.free'])
            # The order selects small ready evaluations before the full additional reader.
            job=next((j for j in pending if free>=j[4]),None)
            if job:
                key,model,*_=job
                rc=subprocess.run([sys.executable,str(Path(__file__).resolve()),gpu,str(anchor),'--job',key]+(['--successor'] if successor else []),
                                  env=job_env(gpu,model)).returncode
                if rc not in (0,75):
                    failed.add(key)  # Leave verified checkpoints to the original serial fallback.
                    log('pending_serial_retry',job=key,exit=rc)
                if rc!=75:continue
            # A client can release a CUDA context without its host process exiting.
            poll=select.poll();fds=[]
            try:
                for r in clients:
                    try:fd=os.pidfd_open(int(r['pid']))
                    except ProcessLookupError:continue
                    fds.append(fd);poll.register(fd,select.POLLIN)
                poll.poll(60000)
            finally:
                for fd in fds:os.close(fd)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gpu');p.add_argument('anchor',type=int);p.add_argument('--job');p.add_argument('--admit')
    p.add_argument("--successor",action="store_true")
    a=p.parse_args()
    if a.admit:
        job=next(j for j in JOBS if j[0]==a.admit)
        result=subprocess.run([sys.executable,str(Path(__file__).resolve()),a.gpu,str(a.anchor),"--job",job[0]],
                              env=job_env(a.gpu,job[1]))
        sys.exit(result.returncode)
    if a.job:sys.exit(child(a.gpu,a.anchor,next(j for j in (SUCCESSOR if a.successor else JOBS) if j[0]==a.job),a.successor))
    run(a.gpu,a.anchor,a.successor)
