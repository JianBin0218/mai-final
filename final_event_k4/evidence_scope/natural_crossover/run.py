import os
import subprocess
import sys
from pathlib import Path
from select_pairs import HERE, OUT, read, digest
from after_job import wait


def main():
    for name in ("evidence-cross-media","evidence-natural-test"):
        if wait(name,OUT.parent/"tmp"/(name+".exit")):
            raise RuntimeError(f"Dependency {name} failed")
    dispatch=read(HERE/"dispatch.json")
    script=Path(dispatch["path"])
    assert digest(script)==dispatch["sha256"]
    env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="24576")
    for model in ("voxtral","qwen","dasheng"):
        subprocess.run(["bash",str(script),"5",model,"17","scope_crossover","matched"],check=True,env=env)
    subprocess.run([sys.executable,str(HERE/"report.py")],check=True)


if __name__=="__main__":
    main()
