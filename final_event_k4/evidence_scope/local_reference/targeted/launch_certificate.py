from pathlib import Path
import json,hashlib,os,sys,subprocess
d=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(d/"certificate.py"),"seal"],check=True)
a=json.loads((d/"certificate_admission.json").read_text());p=Path(a["path"])
assert hashlib.sha256(p.read_bytes()).hexdigest()==a["sha256"]
subprocess.run(["bash",str(p),"5","phi4_text","17","scope_target_certificate","heldout"],env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="34816"),check=True)
