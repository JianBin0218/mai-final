from study import D,E,read,digest,Path
from after_job import wait
import os,sys,subprocess
subprocess.run([sys.executable,str(D/"independent.py"),"seal"],check=True)
if wait("evidence-native-multitopic",E.parent/"tmp/evidence-native-multitopic.exit"):raise RuntimeError("reader did not complete")
a=read(D/"grade_admission.json");p=Path(a["path"]);assert digest(p)==a["sha256"]
subprocess.run(["bash",str(p),"5","phi4_text","17","scope_native_prompt_grade","heldout"],check=True,env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="34816"))
