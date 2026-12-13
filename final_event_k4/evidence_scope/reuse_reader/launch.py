"""Hold the workstation admission lock for a single physical GPU across a wave of readers."""
import fcntl,json,os,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
from study import D as HERE, E as OUT, MODELS, seal as build, read, digest
from same_card import job_env,query

sys.path.append(str(OUT.parent/"model_panel"))
from idle_gpu import select_card

CAP={"qwen":20480,"voxtral":13312,"dasheng":21504}
LOG=OUT.parent/"tmp/evidence-reuse-decoder-admission.jsonl"


def log(**r):
    with LOG.open("a") as f:f.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),**r))+"\n")


def child(m):
    import torch
    assert len(os.sched_getaffinity(0))<=4 and torch.cuda.device_count()==1
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(CAP[m]*2**20/total,0)
    from compare import run
    run(m)


def launch():
    build();os.environ["EVENT_SHARED_MIN_FREE_MIB"]="24576"
    pending=[m for m in ("voxtral","qwen","dasheng") if not (HERE/(m+".json")).exists()]
    while pending:
        with (OUT.parent/"tmp/panel-gpu.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            gpu=select_card("5",["reuse_reader",pending[0]])
            info=next(c for c in query("gpu",["index","uuid","memory.free"]) if c["index"]==gpu)
            group=[pending[0]]
            if len(pending)>1 and int(info["memory.free"])>=CAP[group[0]]+CAP[pending[1]]+4608:group.append(pending[1])
            jobs=[]
            for m in group:
                proc=subprocess.Popen([sys.executable,str(HERE/"launch.py"),m],
                    env=job_env(gpu,m),pass_fds=(guard.fileno(),));jobs.append((m,proc))
                log(event="start",model=m,gpu=gpu,uuid=info["uuid"],pid=proc.pid,cap_mib=CAP[m],group=group)
            failed=[]
            for m,proc in jobs:
                rc=proc.wait();log(event="reaped",model=m,gpu=gpu,pid=proc.pid,returncode=rc)
                if rc:failed.append(m)
                else:
                    p=HERE/(m+".json");assert read(p)["model"]==m
                    pending.remove(m)
            if failed:raise RuntimeError(f"Inspect reader errors, intact checkpoints retained: {failed}")


if __name__=="__main__":
    if len(sys.argv)==1:launch()
    else:
        assert sys.argv[1] in MODELS
        child(sys.argv[1])
