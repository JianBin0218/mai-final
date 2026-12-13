import os,subprocess,sys
from study import D,Path,read,digest
ad=read(D/"admission.json");p=Path(ad["path"]);assert digest(p)==ad["sha256"]
subprocess.run([sys.executable,str(D/"reader.py"),"check"],check=True)
subprocess.run(["bash",str(p),"5","qwen","17","scope_native_multitopic","heldout"],env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="24576"),check=True)
subprocess.run([sys.executable,str(D/"report.py"),"pack"],check=True)
