import os
from pathlib import Path
import subprocess
import sys
from memory import HERE, OUT, read, digest
from after_job import wait


def main():
    # Publish the CPU confirmation as soon as all question-independent headers exist.
    if wait("evidence-bytes-writer",OUT.parent/"tmp/evidence-bytes-writer.exit"):
        raise RuntimeError("Archive writer failed")
    subprocess.run([sys.executable,str(HERE/"byte_report.py"),"header"],check=True)
    if wait("evidence-cross-test",OUT.parent/"tmp/evidence-cross-test.exit"):
        raise RuntimeError("Inspect prior crossover run before submitting")
    cfg=read(HERE/"dispatch.json");script=Path(cfg["path"])
    assert digest(script)==cfg["sha256"]
    env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="24576")
    for m in ("voxtral","qwen","dasheng"):
        subprocess.run(["bash",str(script),"5",m,"17","scope_bytes","fresh"],env=env,check=True)
    subprocess.run([sys.executable,str(HERE/"byte_report.py"),"all"],check=True)


if __name__=="__main__":main()
