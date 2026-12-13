"""Wake on both acoustic and primary grader completion before supplemental scoring."""
import os
from pathlib import Path
import sys
import subprocess

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from after_job import wait
from trace_cost import digest,read


def main():
    for name in ("evidence-answer-grade","evidence-prefix-detail"):
        result=HERE.parents[1]/"tmp"/(name+".exit")
        if wait(name,result):raise RuntimeError(f"Upstream task failed: {name}")
    cfg=read(HERE/"full_grade_admission.json")
    script=Path(cfg["path"])
    assert digest(script)==cfg["sha256"] and digest(HERE/"FULL_ANSWER.md")==cfg["protocol"]
    env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="34816")
    subprocess.run(["bash",str(script),"5","phi4_text","17","scope_grade","full_detail"],env=env,check=True)
    out=read(HERE/"full_grades.json");assert out["grader"]==cfg["grader"] and len(out["links"])==3


if __name__=="__main__":main()
