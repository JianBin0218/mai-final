import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from after_job import wait

def run():
    for job in ("evidence-support-gate","evidence-support-media","evidence-natural-test"):
        rc=wait(job,D.parents[1]/"tmp"/(job+".exit"))
        if rc:raise RuntimeError(f"{job} exited with status {rc}")
    a=json.loads((D/"admission.json").read_text())
    script=Path(a["path"])
    assert hashlib.sha256(script.read_bytes()).hexdigest()==a["sha256"]
    for model in ("voxtral","qwen","dasheng"):
        subprocess.run(["bash",str(script),"5",model,"17","scope_answer_support","human"],
                       env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="24576"),check=True)
    subprocess.run([sys.executable,str(D/"reader_report.py"),"pack"],check=True)
if __name__=="__main__":run()
