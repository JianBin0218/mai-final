import hashlib,json,os,subprocess,sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from after_job import wait


def main():
    stage=D.parents[1]/"tmp"
    rc=wait("evidence-natural-test",stage/"evidence-natural-test.exit")
    if rc:raise RuntimeError(f"Main acoustic readers exited with {rc}")
    a=json.loads((D/"admission.json").read_text());p=Path(a["path"])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==a["sha256"]
    seal=D/"frozen.json";stamp=hashlib.sha256(seal.read_bytes()).hexdigest()
    keys=json.loads(seal.read_text())["keys"]
    for m in ("voxtral","qwen","dasheng"):
        out=D/(m+".json")
        if not out.exists():
            subprocess.run(["bash",str(p),"5",m,"17","scope_prefix_detail","human"],env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="24576"),check=True)
        data=json.loads(out.read_text());assert data["model"]==m and data["stamp"]==stamp and [r["key"] for r in data["rows"]]==keys


if __name__=="__main__":main()
