"""Wait for the current durable job by kernel exit event, then verify its recorded exit code."""
import argparse
import os
from pathlib import Path
import select
import subprocess

def wait(session, result):
    proc=subprocess.run(["tmux","list-panes","-t",session,"-F","#{pane_pid}"],capture_output=True,text=True)
    if proc.returncode==0:
        pids=proc.stdout.splitlines()
        if len(pids)!=1:
            raise RuntimeError(f"Expected one owning pane for {session}, got {pids}")
        try:
            handle=os.pidfd_open(int(pids[0]))
        except ProcessLookupError:
            handle=None
        if handle is not None:
            try:
                poll=select.poll();poll.register(handle,select.POLLIN);poll.poll()
            finally:
                os.close(handle)
    if not result.exists():
        raise RuntimeError(f"{session} has no live producer and no recorded completion at {result}")
    return int(result.read_text().strip())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("session");p.add_argument("result",nargs="?",type=Path)
    a=p.parse_args()
    raise SystemExit(wait(a.session,a.result or Path("final_event_k4/tmp")/(a.session+".exit")))
