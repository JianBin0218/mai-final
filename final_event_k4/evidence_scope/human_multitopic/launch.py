import os,subprocess,sys
from screen import HERE,OUT,read,digest
from after_job import wait
from pathlib import Path


def main():
    if wait("evidence-human-rich-media",OUT.parent/"tmp/evidence-human-rich-media.exit"):raise RuntimeError("media retrieval failed")
    cfg=read(HERE/"admission.json");p=Path(cfg["path"]);assert digest(p)==cfg["sha256"]
    for m in ("voxtral","qwen","dasheng","phi4_text"):
        dest=HERE/("graded.json" if m=="phi4_text" else m+".json")
        if dest.exists():
            assert read(dest)["seal"]==digest(HERE/"frozen.json")
            continue
        env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="34816" if m=="phi4_text" else "24576")
        subprocess.run(["bash",str(p),"5",m,"17","scope_human_multitopic","heldout"],env=env,check=True)
        assert read(dest)["seal"]==digest(HERE/"frozen.json")
    subprocess.run([sys.executable,str(HERE/"results.py")],check=True)

if __name__=="__main__":main()
