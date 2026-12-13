"""Continue on existing job exit events and acquire the common one-GPU workstation lock."""
import os
from pathlib import Path
import subprocess
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
sys.path.insert(0,str(D.parent))
from after_job import wait
from intake_meetings import sha,read


def main():
    for job in ("evidence-clarify-media","evidence-spoken-transfer"):
        rc=wait(job,D.parents[1]/"tmp"/(job+".exit"))
        if rc:raise RuntimeError(f"{job} exited with status {rc}")
    admission=read(D/"admission.json");script=Path(admission["path"])
    assert sha(script)==admission["sha256"] and (D/"pcm_media.json").exists()
    for model in ("voxtral","qwen","dasheng"):
        subprocess.run(["bash",str(script),"5",model,"17","scope_clarify_pcm","natural"],
                       env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="24576"),check=True)
    subprocess.run([sys.executable,str(D/"pcm_report.py"),"pack"],check=True)

if __name__=="__main__":main()
