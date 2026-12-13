from study import D,E,Path,read,digest
from after_job import wait
import sys,os,subprocess
for job in ("evidence-reuse-decoder-cpu","evidence-reuse-decoder"):
    if wait(job,E.parent/"tmp"/(job+".exit")):raise RuntimeError(job)
subprocess.run([sys.executable,str(D/"report.py"),"pack"],check=True)
a=read(D/"grade_admission.json");p=Path(a["path"]);assert digest(p)==a["sha256"]
subprocess.run(["bash",str(p),"5","phi4_text","17","scope_reuse_decoder","heldout"],env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="34816"),check=True)
subprocess.run([sys.executable,str(D/"report.py"),"all"],check=True)
