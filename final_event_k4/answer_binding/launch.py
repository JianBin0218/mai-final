"""Share only a single physical card. Each child inherits the lock until exit."""
import datetime
import fcntl
import json
import os
import subprocess
import sys
from design import D, K, MODELS, read, setup, sha

sys.path.insert(0, str(K / "model_panel"))
sys.path.insert(0, str(K / "evidence_scope"))
from idle_gpu import select_card, query
from same_card import job_env


def log(**info):
    row = dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), **info)
    with (D/"events.jsonl").open("a") as f:
        f.write(json.dumps(row)+"\n")
    print(row,flush=True)


def main():
    with (D / ".lock").open("a") as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        design = setup()
        for m in MODELS:
            done = D / m / "complete.json"
            if not done.exists():
                with (K / "tmp/panel-gpu.lock").open("a") as guard:
                    fcntl.flock(guard,fcntl.LOCK_EX)
                    os.environ["EVENT_SHARED_MIN_FREE_MIB"]="24000"
                    gpu=select_card("5",["answer_binding",m])
                    info=next(c for c in query("gpu",["index","uuid","memory.free"]) if c["index"]==gpu)
                    assert int(info["memory.free"]) >= 24000
                    with (D/f"{m}.log").open("a") as f:
                        p=subprocess.Popen([sys.executable,"-u",str(D/"score.py"),m],
                          env=job_env(gpu,m),pass_fds=(guard.fileno(),own.fileno()),stdout=f,stderr=subprocess.STDOUT)
                        log(event="start",model=m,gpu=gpu,uuid=info["uuid"],pid=p.pid,design=design)
                        rc=p.wait()
                        log(event="exit",model=m,gpu=gpu,pid=p.pid,returncode=rc)
                        if rc:
                            raise SystemExit(rc)
            meta=read(done)
            assert meta["design"]==design and len(meta["groups"])==72
            assert all(sha(done.parent/n)==v for n,v in meta["groups"].items())


if __name__=="__main__":
    main()
