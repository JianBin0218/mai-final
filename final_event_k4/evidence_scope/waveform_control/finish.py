import os,subprocess,sys
from pathlib import Path
from study import HERE,OUT,digest,read
from after_job import wait
for dep in ("evidence-waveform-read","evidence-answer-grade"):
    if wait(dep,OUT.parent/"tmp"/(dep+".exit")):raise RuntimeError(dep)
cfg=read(HERE/"grade_admission.json");p=Path(cfg["path"])
assert digest(p)==cfg["sha256"]
subprocess.run(["bash",str(p),"5","phi4_text","17","scope_grade","acoustic_alignment"],
               env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="34816"),check=True)
if wait("evidence-independent-outcomes",OUT.parent/"tmp/evidence-independent-outcomes.exit"):raise RuntimeError("primary grades")
subprocess.run([sys.executable,str(HERE/"summary.py")],check=True)
