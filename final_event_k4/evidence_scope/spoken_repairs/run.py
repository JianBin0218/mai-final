"""Run the transfer after the main acoustic sessions and share their single-card admission lock."""
import os
from pathlib import Path
import subprocess
import sys

from intake_meetings import HERE, read, sha
from after_job import wait


def run():
    root=HERE.parents[2]
    assert Path.cwd()==root
    tmp=HERE.parents[1]/"tmp"
    if wait("evidence-natural-test",tmp/"evidence-natural-test.exit"):
        raise RuntimeError("Main acoustic job failed; inspect its exit record before starting transfer.")
    assert (HERE/"windows.json").is_file()
    admission=read(HERE/"admission.json")
    script=Path(admission["path"])
    assert sha(script)==admission["sha256"]
    env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="24576")
    for model in ("voxtral","qwen","dasheng"):
        subprocess.run(["bash",str(script),"5",model,"17","scope_spoken","transfer"],check=True,env=env)
    subprocess.run([sys.executable,str(HERE/"report.py"),"pack"],check=True)


if __name__=="__main__":run()
