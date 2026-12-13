"""Package the paper and replay all new scores in an empty directory."""
import fcntl
import hashlib
import os
import posixpath
import re
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

P=Path(__file__).resolve().parent
B=P/"build"
K=P.parents[1]
D=K/"answer_binding"


def sha(x):
    return hashlib.sha256(x).hexdigest()


def payload():
    result={}
    for p in [*P.glob("*.tex"),P/"binding.pdf", P/"binding.bib",P/"build.sh",P/"make_tables.py",
              P.parent/"cvpr.sty",P.parent/"ieeenat_fullname.bst",P.parent/"focus/evidence.json"]:
        result["final_event_k4/paper/binding/"+p.name]=p.read_bytes()
    for stem in ("PROTOCOL.md","MARGINS.md","margins.py","design.json","design.py","analyze.py","audit.py","test_metrics.py",
                 "score.py","launch.py","run.sh"):
        result["final_event_k4/answer_binding/"+stem]=(D/stem).read_bytes()
    for model in ("qwen","dasheng"):
        folder=D/model
        for path in [*folder.glob("*.json.gz"),*(folder/x for x in
            ("summary.json","margins.json","groups.csv","audit.json","recount.json","complete.json"))]:
            result[f"final_event_k4/answer_binding/{model}/{path.name}"]=path.read_bytes()
    # In the standalone ZIP the guide moves to the root, without the GitHub note.
    _, sep, guide = (P / "REPLAY.md").read_text().partition("\n\n")
    assert sep and guide.startswith("# ")
    def root_link(match):
        path = posixpath.normpath("final_event_k4/paper/binding/" + match[1])
        assert path in result, path
        return "](" + path + ")"
    result["README.md"] = re.sub(r"\]\(((?!https?://|#)[^)]+)\)", root_link, guide).encode()
    result["SHA256SUMS"]="".join(f"{sha(v)}  {k}\n" for k,v in sorted(result.items())).encode()
    return result


def run(name,args,work,log):
    fpath=B/(name+".log")
    with fpath.open("wb") as out:
        p=subprocess.Popen(["taskset","-c","0-3",*args],cwd=work,stdout=out,stderr=subprocess.STDOUT)
        print(name,p.pid,"gpu=none",file=log,end=" ",flush=True)
        rc=p.wait()
        print("exit",rc,file=log,flush=True)
    if rc:
        print(fpath.read_text()[-2500:])
        raise RuntimeError(name)


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      TMPDIR=str(B), PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"])
    with (B/".lock").open("a") as lock, tempfile.TemporaryDirectory(dir=B) as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tmp=Path(tmp)
        contents=payload()
        output=tmp/"binding-replay.zip"
        with ZipFile(output,"w") as z:
            for name,data in sorted(contents.items()):
                info=ZipInfo("audio-binding/"+name,(2026,12,12,0,0,0))
                info.external_attr=0o100644<<16
                z.writestr(info,data,compress_type=ZIP_DEFLATED,compresslevel=6)
        with ZipFile(output) as z:
            assert z.testzip() is None
            z.extractall(tmp)
        folder=tmp/"audio-binding"
        paper=folder/"final_event_k4/paper/binding"
        with (B/"package.log").open("w") as log:
            run("hashes",["sha256sum","-c","SHA256SUMS"],folder,log)
            (paper/"binding.pdf").rename(paper/"original.pdf")
            for name in ("chart","joint","seeds","readout","polarity","identity","aux","margins"):
                (paper/(name+"_rows.tex")).unlink()
            for m in ("qwen","dasheng"):
                for name in ("summary.json","margins.json","groups.csv","recount.json"):
                    (folder/"final_event_k4/answer_binding"/m/name).unlink()
            run("fresh",["bash","build.sh","replay"],paper,log)
            for name in contents:
                if name.endswith(("_rows.tex","summary.json","margins.json","groups.csv","recount.json")):
                    assert (folder/name).read_bytes()==contents[name],name
            for label in ("binding","original"):
                run("render-"+label,["gs","-q","-dSAFER","-dBATCH","-dNOPAUSE","-sDEVICE=png16m","-r108",
                    "-dTextAlphaBits=4","-dGraphicsAlphaBits=4","-o",label+"-%d.png",label+".pdf"],paper,log)
            images=sorted(paper.glob("binding-*.png"))
            assert len(images)==len(list(paper.glob("original-*.png"))) and len(images)>0
            for f in images:
                assert f.read_bytes()==(paper/f.name.replace("binding","original")).read_bytes()
                print(f.name,sha(f.read_bytes()),file=log)
        assert contents==payload()
        output.replace(P/output.name)
        print("Verified",len(contents),"files and",len(images),"pages",sha((P/output.name).read_bytes()))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python assertions enabled")
    main()
